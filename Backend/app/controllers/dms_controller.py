from flask import Response, jsonify
from app.services.dms_detector import DMSStreamManager
import threading
import gc

# Global DMS stream manager instance
dms_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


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
        from app.controllers import blindspot_controller
        if blindspot_controller.camera_manager is not None:
            blindspot_controller._generation_id += 1
            blindspot_controller.camera_manager.stop()
            blindspot_controller.camera_manager = None
    except Exception:
        pass


def start_detection(camera_id):
    """Start the DMS detection with camera pool (near-instant switching)"""
    global dms_manager, _generation_id
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        return {'status': 'error', 'message': 'Operation in progress. Please retry in a few seconds.'}, 409
    
    try:
        # Stop other features' threads (cameras stay in pool)
        _stop_other_features()
        
        # Stop our own previous session (threads only in pool mode)
        if dms_manager is not None:
            _generation_id += 1
            dms_manager.stop()
            dms_manager = None
        
        # Get camera from the persistent pool (opens on first call, instant after)
        from app.services.camera_pool import get_camera
        tcam = get_camera('dms', camera_id)
        
        if tcam is None:
            print("❌ Failed to get DMS camera from pool")
            return {'status': 'error', 'message': 'Failed to open camera'}, 500
        
        # Create manager and inject pool camera (no camera open needed)
        manager = DMSStreamManager(camera_id)
        manager.set_camera(tcam)
        dms_manager = manager
        
        # Start detector threads (near-instant, camera already open)
        if manager.start():
            _generation_id += 1
            return {'status': 'success', 'message': 'DMS detection started'}
        else:
            dms_manager = None
            return {'status': 'error', 'message': 'Failed to start DMS detection'}, 500
    except Exception as e:
        dms_manager = None
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def stop_detection():
    """Stop the DMS detection (threads only, cameras stay in pool)"""
    global dms_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        if dms_manager is not None:
            try:
                dms_manager.stop()
            except Exception:
                pass
            dms_manager = None
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        if dms_manager is not None:
            dms_manager.stop()  # Pool mode: only stops threads
            dms_manager = None
        
        gc.collect()
        
        print("✅ DMS cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    finally:
        _operation_lock.release()


def get_stream_status():
    """Get the current status of the DMS stream"""
    global dms_manager
    if dms_manager is None:
        return {
            'status': 'inactive',
            'running': False,
            'is_drowsy': False,
            'is_yawning': False,
            'ear_value': 0.0,
            'yawn_value': 0.0
        }
    
    is_active = dms_manager.is_active()
    
    if is_active:
        dms_status = dms_manager.get_status()
        return {
            'status': 'active',
            'running': True,
            'is_drowsy': bool(dms_status['is_drowsy']),
            'is_yawning': bool(dms_status['is_yawning']),
            'ear_value': float(dms_status['ear_value']),
            'yawn_value': float(dms_status['yawn_value'])
        }
    else:
        return {
            'status': 'inactive',
            'running': False,
            'is_drowsy': False,
            'is_yawning': False,
            'ear_value': 0.0,
            'yawn_value': 0.0
        }


def generate_frames():
    """Generator function for video streaming - JETSON OPTIMIZED"""
    global dms_manager
    import time
    
    if dms_manager is None or not dms_manager.is_active():
        return
    
    my_generation = _generation_id
    my_manager = dms_manager
    
    consecutive_failures = 0
    max_failures = 30  # After ~1 second of failures, exit gracefully
    last_frame_time = time.time()
    frame_timeout = 5.0  # Exit if no new frame for 5 seconds
    
    while True:
        # Exit immediately if a new session started or manager stopped
        if _generation_id != my_generation:
            break
        if dms_manager is not my_manager or my_manager is None or not my_manager.is_active():
            break
        
        # Check for frame timeout (feed stuck)
        if time.time() - last_frame_time > frame_timeout:
            print("⚠️ DMS feed timeout - no new frames")
            break
            
        frame_bytes = my_manager.get_encoded_frame()
        if frame_bytes is None:
            consecutive_failures += 1
            if consecutive_failures > max_failures:
                break
            time.sleep(0.033)
            continue
        
        consecutive_failures = 0
        last_frame_time = time.time()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ─── SNAPSHOT ENDPOINT (polling-based, no persistent connection) ───

def snapshot():
    """Return a single JPEG frame from the DMS camera (short-lived request)"""
    global dms_manager
    if dms_manager is None or not dms_manager.is_active():
        return Response(status=204)
    try:
        frame_bytes = dms_manager.get_encoded_frame()
        if frame_bytes is None:
            return Response(status=204)
        return Response(frame_bytes, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                                 'Pragma': 'no-cache'})
    except Exception:
        return Response(status=204)
