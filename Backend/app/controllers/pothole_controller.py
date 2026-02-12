from flask import Response, jsonify
from app.services.pothole_detector import VideoStreamManager, DualCameraManager
import threading
import time

# Global video stream manager instance (for backward compatibility with single camera)
video_manager = None
# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


def initialize_cameras(top_cam_id=0, bottom_cam_id=2, camera_mode='top'):
    """Initialize the dual camera manager with optional single camera mode"""
    global camera_manager
    if camera_manager is None:
        camera_manager = DualCameraManager(top_cam_id, bottom_cam_id, camera_mode)
    return camera_manager


def start_detection(top_cam_id=0, bottom_cam_id=2, camera_mode='top'):
    """Start the pothole detection with single or dual camera mode"""
    global camera_manager, video_manager, _generation_id
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("❌ Could not acquire lock within timeout")
        return {'status': 'error', 'message': 'System busy, please try again in a moment'}, 409
    
    try:
        print(f"🚀 Starting pothole detection - camera_mode: {camera_mode}")
        
        # CRITICAL: Load the detector model FIRST before creating camera manager
        from flask import current_app
        from app.services.pothole_detector import get_global_detector
        model_path = current_app.config.get('MODEL_PATH')
        if model_path:
            print(f"   Loading pothole detection model...")
            get_global_detector(model_path)
        
        # === SELF-HEALING START (like browser refresh) ===
        # After long sessions, stop() can BLOCK (thread joins, V4L2 stuck, etc).
        # Use non-blocking nuke instead: signal threads, force-release cameras,
        # release lock. Then wait briefly for V4L2 to settle.
        if camera_manager is not None:
            print("🔄 Self-healing: Nuking previous pothole session...")
            _generation_id += 1  # Kill lingering MJPEG generators immediately
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(camera_manager, 'pothole')
            camera_manager = None
        
        if video_manager is not None:
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(video_manager, 'pothole')
            video_manager = None
        
        # V4L2 settle time — give kernel time to release device after cap.release()
        time.sleep(0.3)
        
        manager = initialize_cameras(top_cam_id, bottom_cam_id, camera_mode)
        
        # Run start() in a thread with timeout to prevent _operation_lock from being held forever
        # if _open_cameras() hangs (e.g., old unreleased cap still holds V4L2 device)
        start_result = [False]
        start_error = [None]
        def _do_start():
            try:
                start_result[0] = manager.start()
            except Exception as e:
                start_error[0] = e
        
        start_thread = threading.Thread(target=_do_start, daemon=True)
        start_thread.start()
        start_thread.join(timeout=10.0)  # 10s max for camera open
        
        if start_thread.is_alive():
            print("❌ Camera start timed out (V4L2 device may be stuck)")
            try:
                manager.is_running = False
                manager._stop_event.set()
            except:
                pass
            camera_manager = None
            return {'status': 'error', 'message': 'Camera start timed out - please try again'}, 500
        
        if start_error[0]:
            raise start_error[0]
        
        if start_result[0]:
            _generation_id += 1  # Invalidate stale MJPEG generators
            print(f"✓ Pothole detection started in {camera_mode} mode")
            return {'status': 'success', 'message': f'Detection started in {camera_mode} mode'}
        else:
            camera_manager = None
            print("❌ Failed to start stream")
            return {'status': 'error', 'message': 'Failed to start stream'}, 500
    except Exception as e:
        print(f"❌ Error in start_detection: {e}")
        camera_manager = None
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def stop_detection():
    """Stop the pothole detection stream and reset manager for clean restart"""
    global camera_manager, video_manager, _generation_id
    import gc
    import torch
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    print("🛑 Stopping pothole detection...")
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("⚠️ Could not acquire lock for stop, nuking...")
        from app.services.camera_manager import force_nuke_manager
        for mgr in [camera_manager, video_manager]:
            if mgr is not None:
                force_nuke_manager(mgr, 'pothole')
        camera_manager = None
        video_manager = None
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        from app.services.camera_manager import force_nuke_manager
        
        # Nuke dual camera manager (non-blocking)
        if camera_manager is not None:
            print("   Nuking dual camera manager...")
            force_nuke_manager(camera_manager, 'pothole')
            camera_manager = None
        
        # Nuke old single camera manager (backward compatibility)
        if video_manager is not None:
            print("   Nuking single camera manager...")
            force_nuke_manager(video_manager, 'pothole')
            video_manager = None
        
        # NOTE: Do NOT unload the model here - it's cached as a singleton.
        # Reloading the UNet model takes 5-10s on Jetson and kills view-switch speed.
        # Model stays in memory for fast restart; freed on app shutdown.
        
        # JETSON: Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        gc.collect()
        
        print("✅ Pothole cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    except Exception as e:
        print(f"❌ Error in stop_detection: {e}")
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def get_stream_status():
    """Get the current status of the pothole detection"""
    global camera_manager, video_manager
    
    # Check dual camera manager first
    if camera_manager is not None:
        is_active = camera_manager.is_active()
        top_danger = camera_manager.is_top_danger() if is_active else False
        bottom_danger = camera_manager.is_bottom_danger() if is_active else False
        
        return {
            'status': 'active' if is_active else 'inactive',
            'running': bool(is_active),
            'top_pothole_detected': bool(top_danger),
            'bottom_pothole_detected': bool(bottom_danger),
            'pothole_detected': bool(top_danger or bottom_danger),  # Legacy compatibility
            'camera_mode': camera_manager.camera_mode
        }
    
    # Fallback to old single camera manager
    if video_manager is not None:
        is_active = video_manager.is_active()
        pothole_detected = video_manager.is_pothole_detected() if is_active else False
        
        return {
            'status': 'active' if is_active else 'inactive',
            'running': bool(is_active),
            'pothole_detected': bool(pothole_detected),
            'camera_mode': 'single'
        }
    
    # Nothing running
    return {
        'status': 'inactive',
        'running': False,
        'pothole_detected': False,
        'top_pothole_detected': False,
        'bottom_pothole_detected': False,
        'camera_mode': 'none'
    }


def generate_frames():
    """Generator function for video streaming - JETSON OPTIMIZED"""
    global video_manager
    import time
    
    if video_manager is None or not video_manager.is_active():
        return
    
    consecutive_failures = 0
    max_failures = 30  # After ~1 second of failures, exit gracefully
    last_frame_time = time.time()
    frame_timeout = 5.0  # Exit if no new frame for 5 seconds
    
    while True:
        # Check if manager is still active (quick exit on stop)
        if video_manager is None or not video_manager.is_active():
            break
        
        # Check for frame timeout (feed stuck)
        if time.time() - last_frame_time > frame_timeout:
            print("⚠️ Pothole feed timeout - no new frames")
            break
            
        # Get pre-encoded frame for better performance
        frame_bytes = video_manager.get_encoded_frame()
        if frame_bytes is None:
            consecutive_failures += 1
            if consecutive_failures > max_failures:
                # Too many failures, exit to prevent browser hang
                break
            time.sleep(0.033)  # ~30fps rate limiting, prevents CPU spin
            continue
        
        consecutive_failures = 0  # Reset on success
        last_frame_time = time.time()  # Update last frame time
        
        # Stream the pre-encoded frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


def generate_top_frames():
    """Generator function for top camera video streaming"""
    global camera_manager
    import time
    
    if camera_manager is None or not camera_manager.is_active():
        return
    
    my_generation = _generation_id
    my_manager = camera_manager
    
    consecutive_failures = 0
    max_failures = 30
    last_frame_time = time.time()
    frame_timeout = 5.0
    
    while True:
        if _generation_id != my_generation:
            break
        if camera_manager is not my_manager or my_manager is None or not my_manager.is_active():
            break
        
        if time.time() - last_frame_time > frame_timeout:
            break
        
        frame_bytes = my_manager.get_top_encoded_frame()
        
        if frame_bytes is None:
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                break
            time.sleep(0.033)
            continue
        
        consecutive_failures = 0
        last_frame_time = time.time()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


def generate_bottom_frames():
    """Generator function for bottom camera video streaming"""
    global camera_manager
    import time
    
    if camera_manager is None or not camera_manager.is_active():
        return
    
    my_generation = _generation_id
    my_manager = camera_manager
    
    consecutive_failures = 0
    max_failures = 30
    last_frame_time = time.time()
    frame_timeout = 5.0
    
    while True:
        if _generation_id != my_generation:
            break
        if camera_manager is not my_manager or my_manager is None or not my_manager.is_active():
            break
        
        if time.time() - last_frame_time > frame_timeout:
            break
        
        frame_bytes = my_manager.get_bottom_encoded_frame()
        
        if frame_bytes is None:
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                break
            time.sleep(0.033)
            continue
        
        consecutive_failures = 0
        last_frame_time = time.time()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


def top_video_feed():
    """Top camera video streaming route"""
    return Response(generate_top_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


def bottom_video_feed():
    """Bottom camera video streaming route"""
    return Response(generate_bottom_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


def video_feed():
    """Video streaming route - LEGACY (uses top camera if dual mode)"""
    # If dual camera manager is active, use top camera
    if camera_manager is not None and camera_manager.is_active():
        return Response(generate_top_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    
    # Otherwise use old single camera feed
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ─── SNAPSHOT ENDPOINTS (polling-based, no persistent connections) ───
# Each request returns a single JPEG and completes immediately.
# Frontend polls these at ~20-30fps via setInterval + fetch.
# This eliminates the root cause of stuck cameras: MJPEG persistent
# HTTP connections that browsers don't reliably close.

def top_snapshot():
    """Return a single JPEG frame from the top camera (short-lived request)"""
    global camera_manager
    if camera_manager is None or not camera_manager.is_active():
        return Response(status=204)
    try:
        frame_bytes = camera_manager.get_top_encoded_frame()
        if frame_bytes is None:
            return Response(status=204)
        return Response(frame_bytes, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                                 'Pragma': 'no-cache'})
    except Exception:
        return Response(status=204)


def bottom_snapshot():
    """Return a single JPEG frame from the bottom camera (short-lived request)"""
    global camera_manager
    if camera_manager is None or not camera_manager.is_active():
        return Response(status=204)
    try:
        frame_bytes = camera_manager.get_bottom_encoded_frame()
        if frame_bytes is None:
            return Response(status=204)
        return Response(frame_bytes, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                                 'Pragma': 'no-cache'})
    except Exception:
        return Response(status=204)


def debug_info():
    """Debug endpoint — returns detailed camera/thread/frame state"""
    global camera_manager
    if camera_manager is None:
        return jsonify({'status': 'no_manager', 'message': 'camera_manager is None'})
    
    mgr = camera_manager
    info = {
        'is_running': mgr.is_running,
        'is_active': mgr.is_active(),
        'camera_mode': mgr.camera_mode,
        'is_jetson': mgr.is_jetson,
        'top_cam_id': mgr.top_cam_id,
        'bottom_cam_id': mgr.bottom_cam_id,
        'top_cap': {
            'exists': mgr.top_cap is not None,
            'isOpened': mgr.top_cap.isOpened() if mgr.top_cap else False,
        },
        'bottom_cap': {
            'exists': mgr.bottom_cap is not None,
            'isOpened': mgr.bottom_cap.isOpened() if mgr.bottom_cap else False,
        },
        'top_encoded_frame': mgr.top_encoded_frame is not None,
        'top_encoded_frame_size': len(mgr.top_encoded_frame) if mgr.top_encoded_frame else 0,
        'bottom_encoded_frame': mgr.bottom_encoded_frame is not None,
        'bottom_encoded_frame_size': len(mgr.bottom_encoded_frame) if mgr.bottom_encoded_frame else 0,
        'top_video_thread_alive': mgr._top_video_thread.is_alive() if mgr._top_video_thread else False,
        'top_ai_thread_alive': mgr._top_ai_thread.is_alive() if mgr._top_ai_thread else False,
        'bottom_video_thread_alive': mgr._bottom_video_thread.is_alive() if mgr._bottom_video_thread else False,
        'bottom_ai_thread_alive': mgr._bottom_ai_thread.is_alive() if mgr._bottom_ai_thread else False,
        'detector_loaded': mgr.detector is not None,
        'detector_device': mgr.detector.device if mgr.detector and hasattr(mgr.detector, 'device') else 'unknown',
        'stop_event_set': mgr._stop_event.is_set(),
    }
    return jsonify(info)
