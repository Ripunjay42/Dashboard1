from flask import Response, jsonify
from app.services.dms_detector import DMSStreamManager
import threading

# Global DMS stream manager instance
dms_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


def _clear_other_controllers():
    """Clear other controllers' global managers to prevent stale references after nuke."""
    try:
        from app.controllers import pothole_controller
        if pothole_controller.camera_manager is not None:
            pothole_controller.camera_manager = None
        if pothole_controller.video_manager is not None:
            pothole_controller.video_manager = None
    except Exception:
        pass
    try:
        from app.controllers import blindspot_controller
        if blindspot_controller.camera_manager is not None:
            blindspot_controller.camera_manager = None
    except Exception:
        pass


def initialize_stream(camera_id):
    """Initialize the DMS stream manager"""
    global dms_manager
    if dms_manager is None:
        dms_manager = DMSStreamManager(camera_id)
    return dms_manager


def start_detection(camera_id):
    """Start the DMS detection stream"""
    global dms_manager, _generation_id
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        return {'status': 'error', 'message': 'Operation in progress (cleanup taking longer than expected). Please retry in a few seconds.'}, 409
    
    try:
        import time
        from app.services.camera_manager import nuke_all_services, register_active_service, unregister_service
        
        # ⚡ FAST SWITCH: Nuke ALL other services (pothole, blindspot) so camera lock is free
        nuke_all_services(except_service='dms')
        
        # Also clear other controllers' globals to prevent stale references
        _clear_other_controllers()
        
        # === SELF-HEALING: Nuke our own previous session ===
        if dms_manager is not None:
            print("🔄 Self-healing: Nuking previous DMS session...")
            _generation_id += 1  # Kill lingering MJPEG generators immediately
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(dms_manager, 'dms')
            dms_manager = None
            print("✓ Previous DMS session nuked")
        
        unregister_service('dms')
        
        # V4L2 settle time — reduced for fast switching
        time.sleep(0.1)
        
        manager = initialize_stream(camera_id)
        
        if manager.start():
            _generation_id += 1  # Invalidate stale MJPEG generators
            register_active_service('dms', dms_manager)
            return {'status': 'success', 'message': 'DMS detection started'}
        else:
            dms_manager = None
            unregister_service('dms')
            return {'status': 'error', 'message': 'Failed to open camera'}, 500
    except Exception as e:
        dms_manager = None
        unregister_service('dms')
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def stop_detection():
    """Stop the DMS detection stream and reset manager for clean restart"""
    global dms_manager, _generation_id
    import gc
    import torch
    from app.services.camera_manager import unregister_service
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    # Unregister from service registry immediately
    unregister_service('dms')
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        if dms_manager is not None:
            print("⚠️ CLEANUP: Lock busy, nuking DMS manager...")
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(dms_manager, 'dms')
            dms_manager = None
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        if dms_manager is not None:
            print("🧹 CLEANUP: Nuking DMS detection...")
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(dms_manager, 'dms')
            dms_manager = None
            
            # JETSON: Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            gc.collect()
            
            print("✅ CLEANUP: DMS cleanup complete")
            return {'status': 'success', 'message': 'Detection stopped'}
        return {'status': 'success', 'message': 'Detection was not running'}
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
