from flask import Response, jsonify
from app.services.pothole_detector import VideoStreamManager, DualCameraManager
import threading
import traceback
import time
import gc
import sys

# Global video stream manager instance (for backward compatibility with single camera)
video_manager = None
# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


def _stop_other_features():
    """
    Stop other features' detector threads ONLY.
    Camera release is handled by switch_feature() in parallel with opening new cameras.
    """
    # Stop blindspot
    try:
        from app.controllers import blindspot_controller
        mgr = blindspot_controller.camera_manager
        if mgr is not None:
            blindspot_controller._generation_id += 1
            blindspot_controller.camera_manager = None
            try:
                mgr.stop()
            except Exception as e:
                print(f"⚠️ Error stopping blindspot during switch: {e}")
    except Exception as e:
        print(f"⚠️ Error in _stop_other_features (blindspot): {e}")

    # Stop DMS
    try:
        from app.controllers import dms_controller
        mgr = dms_controller.dms_manager
        if mgr is not None:
            dms_controller._generation_id += 1
            dms_controller.dms_manager = None
            try:
                mgr.stop()
            except Exception as e:
                print(f"⚠️ Error stopping DMS during switch: {e}")
    except Exception as e:
        print(f"⚠️ Error in _stop_other_features (dms): {e}")


def start_detection(top_cam_id=0, bottom_cam_id=2, camera_mode='top'):
    """Start the pothole detection with camera pool (near-instant switching)"""
    global camera_manager, video_manager, _generation_id
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("❌ Could not acquire lock within timeout")
        return {'status': 'error', 'message': 'System busy, please try again in a moment'}, 409
    
    try:
        print(f"🚀 Starting pothole detection - camera_mode: {camera_mode}")
        sys.stdout.flush()
        
        # Load the detector model (singleton, fast if already loaded)
        try:
            from flask import current_app
            from app.services.pothole_detector import get_global_detector
            model_path = current_app.config.get('MODEL_PATH')
            if model_path:
                get_global_detector(model_path)
            print("   ✓ Pothole detector ready")
            sys.stdout.flush()
        except Exception as e:
            print(f"❌ Failed to load pothole detector: {e}\n{traceback.format_exc()}")
            sys.stdout.flush()
            return {'status': 'error', 'message': f'Failed to load detection model: {str(e)}'}, 500
        
        # Stop other features' detection threads (no camera release here)
        _stop_other_features()
        
        # Stop our own previous session
        if camera_manager is not None:
            _generation_id += 1
            old_mgr = camera_manager
            camera_manager = None
            try:
                old_mgr.stop()
            except Exception:
                pass
        
        if video_manager is not None:
            old_vmgr = video_manager
            video_manager = None
            try:
                old_vmgr.stop()
            except Exception:
                pass
        
        # PARALLEL camera switch: releases old feature cameras + opens new ones simultaneously
        try:
            from app.services.camera_pool import switch_feature
            camera_map = {'pothole_top': top_cam_id, 'pothole_bottom': bottom_cam_id}
            cam_results = switch_feature('pothole', camera_map)
            top_tcam = cam_results.get('pothole_top')
            bottom_tcam = cam_results.get('pothole_bottom')
            print(f"   Camera pool: top={'OK' if top_tcam else 'NONE'}, "
                  f"bottom={'OK' if bottom_tcam else 'NONE'}")
            sys.stdout.flush()
        except Exception as e:
            print(f"❌ Camera pool error: {e}\n{traceback.format_exc()}")
            sys.stdout.flush()
            return {'status': 'error', 'message': f'Camera pool error: {str(e)}'}, 500
        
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
            print(f"✅ Pothole detection started in {camera_mode} mode")
            sys.stdout.flush()
            return {'status': 'success', 'message': f'Detection started in {camera_mode} mode'}
        else:
            camera_manager = None
            print("❌ Failed to start stream")
            sys.stdout.flush()
            return {'status': 'error', 'message': 'Failed to start stream'}, 500
    except Exception as e:
        print(f"❌ Error in start_detection: {e}\n{traceback.format_exc()}")
        sys.stdout.flush()
        camera_manager = None
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass


def stop_detection():
    """Stop the pothole detection (threads only, cameras stay in pool)"""
    global camera_manager, video_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    print("🛑 Stopping pothole detection...")
    
    # Prevent concurrent start/stop operations with timeout
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("⚠️ Could not acquire lock for stop, forcing...")
        mgr = camera_manager
        if mgr is not None:
            camera_manager = None
            try:
                mgr.stop()
            except Exception:
                pass
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        mgr = camera_manager
        if mgr is not None:
            camera_manager = None  # Clear reference FIRST
            try:
                mgr.stop()  # Stop detector threads
            except Exception as e:
                print(f"⚠️ Error during pothole stop: {e}")
        
        vmgr = video_manager
        if vmgr is not None:
            video_manager = None
            try:
                vmgr.stop()
            except Exception:
                pass
        
        # Release pothole cameras from pool so other features can use Jetson resources
        try:
            from app.services.camera_pool import release_feature_cameras
            release_feature_cameras('pothole')
        except Exception:
            pass
        
        gc.collect()
        
        print("✅ Pothole cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    except Exception as e:
        print(f"❌ Error in stop_detection: {e}")
        camera_manager = None
        video_manager = None
        return {'status': 'success', 'message': 'Stop completed with cleanup'}
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass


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
