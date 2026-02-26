from flask import Response, jsonify
from app.services.blindspot_detector import DualCameraManager
import threading
import gc

# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG stream generators check this to exit


def _stop_other_features():
    """Stop other features' detector threads (cameras stay in pool)."""
    try:
        from app.controllers import pothole_controller
        if pothole_controller.camera_manager is not None:
            pothole_controller._generation_id += 1
            pothole_controller.camera_manager.stop()
            pothole_controller.camera_manager = None
        if pothole_controller.video_manager is not None:
            try:
                pothole_controller.video_manager.stop()
            except Exception:
                pass
            pothole_controller.video_manager = None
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


def start_detection(left_cam_id=0, right_cam_id=1, camera_mode='left'):
    """Start the blind spot detection with camera pool (near-instant switching)"""
    global camera_manager, _generation_id
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        return {'status': 'error', 'message': 'Operation in progress. Please retry in a few seconds.'}, 409
    
    try:
        # Load detector model (singleton, fast if already loaded)
        from app.services.blindspot_detector import get_global_detector
        get_global_detector()
        
        # Stop other features' threads (cameras stay in pool)
        _stop_other_features()
        
        # Stop our own previous session (threads only in pool mode)
        if camera_manager is not None:
            _generation_id += 1
            camera_manager.stop()
            camera_manager = None
        
        # Get cameras from the persistent pool (opens on first call, instant after)
        from app.services.camera_pool import get_camera
        left_tcam = get_camera('blindspot_left', left_cam_id)
        right_tcam = get_camera('blindspot_right', right_cam_id)
        
        if left_tcam is None and right_tcam is None:
            print("❌ Failed to get any cameras from pool")
            return {'status': 'error', 'message': 'Failed to open cameras'}, 500
        
        # Create manager and inject pool cameras (no camera open needed)
        manager = DualCameraManager(left_cam_id, right_cam_id, camera_mode)
        manager.set_cameras(left_tcam, right_tcam)
        camera_manager = manager
        
        # Start detector threads (near-instant, cameras already open)
        if manager.start():
            _generation_id += 1
            return {'status': 'success', 'message': 'Detection started'}
        else:
            camera_manager = None
            return {'status': 'error', 'message': 'Failed to start detection'}, 500
    except Exception as e:
        camera_manager = None
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def stop_detection():
    """Stop the blind spot detection (threads only, cameras stay in pool)"""
    global camera_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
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
        
        gc.collect()
        
        print("✅ Blindspot cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    finally:
        _operation_lock.release()


def get_stream_status():
    """Get the current status of the blind spot detection"""
    global camera_manager
    if camera_manager is None:
        return {
            'status': 'inactive', 
            'running': False, 
            'left_danger': False,
            'right_danger': False
        }
    
    is_active = camera_manager.is_active()
    left_danger = camera_manager.is_left_danger() if is_active else False
    right_danger = camera_manager.is_right_danger() if is_active else False
    
    return {
        'status': 'active' if is_active else 'inactive', 
        'running': bool(is_active),
        'left_danger': bool(left_danger),
        'right_danger': bool(right_danger)
    }


def generate_left_frames():
    """Generator function for left camera video streaming - JETSON OPTIMIZED"""
    global camera_manager
    import time
    
    if camera_manager is None or not camera_manager.is_active():
        return
    
    # Capture references at start - exit if they change (camera switch happened)
    my_generation = _generation_id
    my_manager = camera_manager
    
    consecutive_failures = 0
    max_failures = 30  # After ~1 second of failures, exit gracefully
    last_frame_time = time.time()
    frame_timeout = 5.0  # Exit if no new frame for 5 seconds
    
    while True:
        try:
            # Exit immediately if a new session started (camera switch) or manager stopped
            if _generation_id != my_generation:
                break
            if camera_manager is not my_manager or my_manager is None or not my_manager.is_active():
                break
            
            # Check for frame timeout (feed stuck)
            if time.time() - last_frame_time > frame_timeout:
                print("⚠️ Blindspot left feed timeout - no new frames")
                break
                
            frame_bytes = my_manager.get_left_frame()
            if frame_bytes is None:
                consecutive_failures += 1
                if consecutive_failures > max_failures:
                    # Too many failures, exit to prevent browser hang
                    break
                time.sleep(0.033)  # ~30fps rate limiting, prevents CPU spin
                continue
            
            consecutive_failures = 0  # Reset on success
            last_frame_time = time.time()  # Update last frame time
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except (GeneratorExit, StopIteration):
            # Client disconnected or generator stopped
            break
        except Exception as e:
            print(f"⚠️ Left feed error: {e}")
            break


def generate_right_frames():
    """Generator function for right camera video streaming - JETSON OPTIMIZED"""
    global camera_manager
    import time
    
    if camera_manager is None or not camera_manager.is_active():
        return
    
    # Capture references at start - exit if they change (camera switch happened)
    my_generation = _generation_id
    my_manager = camera_manager
    
    consecutive_failures = 0
    max_failures = 30  # After ~1 second of failures, exit gracefully
    last_frame_time = time.time()
    frame_timeout = 5.0  # Exit if no new frame for 5 seconds
    
    while True:
        try:
            # Exit immediately if a new session started (camera switch) or manager stopped
            if _generation_id != my_generation:
                break
            if camera_manager is not my_manager or my_manager is None or not my_manager.is_active():
                break
            
            # Check for frame timeout (feed stuck)
            if time.time() - last_frame_time > frame_timeout:
                print("⚠️ Blindspot right feed timeout - no new frames")
                break
                
            frame_bytes = my_manager.get_right_frame()
            if frame_bytes is None:
                consecutive_failures += 1
                if consecutive_failures > max_failures:
                    # Too many failures, exit to prevent browser hang
                    break
                time.sleep(0.033)  # ~30fps rate limiting, prevents CPU spin
                continue
            
            consecutive_failures = 0  # Reset on success
            last_frame_time = time.time()  # Update last frame time
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except (GeneratorExit, StopIteration):
            # Client disconnected or generator stopped
            break
        except Exception as e:
            print(f"⚠️ Right feed error: {e}")
            break


def left_video_feed():
    """Left camera video streaming route"""
    return Response(generate_left_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


def right_video_feed():
    """Right camera video streaming route"""
    return Response(generate_right_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ─── SNAPSHOT ENDPOINTS (polling-based, no persistent connections) ───
# Each request returns a single JPEG and completes immediately.
# Frontend polls these at ~20-30fps via setInterval + fetch.
# This eliminates the root cause of stuck cameras: MJPEG persistent
# HTTP connections that browsers don't reliably close.

def left_snapshot():
    """Return a single JPEG frame from the left camera (short-lived request)"""
    global camera_manager
    if camera_manager is None or not camera_manager.is_active():
        return Response(status=204)  # No content
    try:
        frame_bytes = camera_manager.get_left_frame()
        if frame_bytes is None:
            return Response(status=204)
        return Response(frame_bytes, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                                 'Pragma': 'no-cache'})
    except Exception:
        return Response(status=204)


def right_snapshot():
    """Return a single JPEG frame from the right camera (short-lived request)"""
    global camera_manager
    if camera_manager is None or not camera_manager.is_active():
        return Response(status=204)
    try:
        frame_bytes = camera_manager.get_right_frame()
        if frame_bytes is None:
            return Response(status=204)
        return Response(frame_bytes, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                                 'Pragma': 'no-cache'})
    except Exception:
        return Response(status=204)
