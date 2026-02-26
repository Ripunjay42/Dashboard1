from flask import Response, jsonify
from app.services.pothole_detector import VideoStreamManager, DualCameraManager
import threading
import time
import gc

# Global video stream manager instance (for backward compatibility with single camera)
video_manager = None
# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


def _stop_other_features():
    """Stop other features' detector threads (cameras stay in pool)."""
    try:
        from app.controllers import blindspot_controller
        if blindspot_controller.camera_manager is not None:
            blindspot_controller._generation_id += 1
            blindspot_controller.camera_manager.stop()
            blindspot_controller.camera_manager = None
    except Exception:
        pass
    try:
        from app.controllers import dms_controller
        if dms_controller.dms_manager is not None:
            dms_controller._generation_id += 1
            dms_controller.dms_manager.stop()
            dms_controller.dms_manager = None
    except Exception:
        pass


def start_detection(top_cam_id=0, bottom_cam_id=2, camera_mode='top'):
    """Start the pothole detection with camera pool (near-instant switching)"""
    global camera_manager, video_manager, _generation_id
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("❌ Could not acquire lock within timeout")
        return {'status': 'error', 'message': 'System busy, please try again in a moment'}, 409
    
    try:
        print(f"🚀 Starting pothole detection - camera_mode: {camera_mode}")
        
        # Load the detector model (singleton, fast if already loaded)
        from flask import current_app
        from app.services.pothole_detector import get_global_detector
        model_path = current_app.config.get('MODEL_PATH')
        if model_path:
            get_global_detector(model_path)
        
        # Stop other features' threads (cameras stay in pool)
        _stop_other_features()
        
        # Stop our own previous session (threads only in pool mode)
        if camera_manager is not None:
            _generation_id += 1
            camera_manager.stop()
            camera_manager = None
        
        if video_manager is not None:
            try:
                video_manager.stop()
            except Exception:
                pass
            video_manager = None
        
        # Get cameras from the persistent pool (opens on first call, instant after)
        from app.services.camera_pool import get_camera
        top_tcam = get_camera('pothole_top', top_cam_id)
        bottom_tcam = get_camera('pothole_bottom', bottom_cam_id)
        
        if top_tcam is None and bottom_tcam is None:
            print("❌ Failed to get any cameras from pool")
            return {'status': 'error', 'message': 'Failed to open cameras'}, 500
        
        # Create manager and inject pool cameras (no camera open needed)
        manager = DualCameraManager(top_cam_id, bottom_cam_id, camera_mode)
        manager.set_cameras(top_tcam, bottom_tcam)
        camera_manager = manager
        
        # Start detector threads (near-instant, cameras already open)
        if manager.start():
            _generation_id += 1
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
    """Stop the pothole detection (threads only, cameras stay in pool)"""
    global camera_manager, video_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    print("🛑 Stopping pothole detection...")
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("⚠️ Could not acquire lock for stop, forcing...")
        if camera_manager is not None:
            try:
                camera_manager.stop()
            except Exception:
                pass
            camera_manager = None
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        if camera_manager is not None:
            camera_manager.stop()  # Pool mode: only stops threads
            camera_manager = None
        
        if video_manager is not None:
            try:
                video_manager.stop()
            except Exception:
                pass
            video_manager = None
        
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
