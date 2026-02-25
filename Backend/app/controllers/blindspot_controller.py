from flask import Response, jsonify
from app.services.blindspot_detector import DualCameraManager
import threading

# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG stream generators check this to exit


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
        from app.controllers import dms_controller
        if dms_controller.dms_manager is not None:
            dms_controller.dms_manager = None
    except Exception:
        pass


def initialize_cameras(left_cam_id=0, right_cam_id=1, camera_mode='left'):
    """Initialize the dual camera manager with optional single camera mode"""
    global camera_manager
    if camera_manager is None:
        camera_manager = DualCameraManager(left_cam_id, right_cam_id, camera_mode)
    return camera_manager


def start_detection(left_cam_id=0, right_cam_id=1, camera_mode='left'):
    """Start the blind spot detection with single or dual camera mode"""
    global camera_manager, _generation_id
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        return {'status': 'error', 'message': 'Operation in progress (cleanup taking longer than expected). Please retry in a few seconds.'}, 409
    
    try:
        import time
        from app.services.camera_manager import acquire_camera_lock, release_camera_lock, nuke_all_services, register_active_service, unregister_service
        
        # ⚡ FAST SWITCH: Nuke ALL other services (pothole, dms) so camera lock is free
        nuke_all_services(except_service='blindspot')
        
        # Also clear other controllers' globals to prevent stale references
        _clear_other_controllers()
        
        # === SELF-HEALING: Nuke our own previous session ===
        if camera_manager is not None:
            print("🔄 Self-healing: Nuking previous blindspot session...")
            _generation_id += 1  # Kill lingering MJPEG generators immediately
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(camera_manager, 'blindspot')
            camera_manager = None
            print("✓ Previous blindspot session nuked")
        
        unregister_service('blindspot')
        
        # V4L2 settle time — reduced for fast switching
        time.sleep(0.1)
        
        manager = initialize_cameras(left_cam_id, right_cam_id, camera_mode)
        
        # JETSON: Acquire camera lock FIRST to prevent race conditions
        if not acquire_camera_lock('blindspot', timeout=5.0):
            print("❌ Could not acquire camera lock - another service may be using the camera")
            return {'status': 'error', 'message': 'Failed to acquire camera lock (another service is using cameras)'}, 500
        
        # Load detector model first (singleton, fast if already loaded)
        from app.services.blindspot_detector import get_global_detector
        get_global_detector()
        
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
            # start() is stuck (camera open blocked) - abort
            print("❌ Camera start timed out (V4L2 device may be stuck)")
            try:
                manager.running = False
                manager.active = False
                manager._stop_event.set()
            except:
                pass
            release_camera_lock('blindspot')
            camera_manager = None
            return {'status': 'error', 'message': 'Camera start timed out - please try again'}, 500
        
        if start_error[0]:
            raise start_error[0]
        
        if start_result[0]:
            _generation_id += 1  # Invalidate any stale MJPEG stream generators
            register_active_service('blindspot', camera_manager)
            return {'status': 'success', 'message': 'Detection started'}
        else:
            # IMPORTANT: Release lock if start failed
            release_camera_lock('blindspot')
            camera_manager = None
            unregister_service('blindspot')
            return {'status': 'error', 'message': 'Failed to start detection'}, 500
    except Exception as e:
        # IMPORTANT: Release lock on any exception
        try:
            from app.services.camera_manager import release_camera_lock
            release_camera_lock('blindspot')
        except:
            pass
        camera_manager = None
        unregister_service('blindspot')
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        _operation_lock.release()


def stop_detection():
    """Stop the blind spot detection and reset manager for clean restart"""
    global camera_manager, _generation_id
    import gc
    import torch
    from app.services.camera_manager import unregister_service
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    # Unregister from service registry immediately
    unregister_service('blindspot')
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        # Lock busy - use non-blocking nuke instead of just signaling
        if camera_manager is not None:
            print("⚠️ CLEANUP: Lock busy, nuking blindspot manager...")
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(camera_manager, 'blindspot')
            camera_manager = None
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        if camera_manager is not None:
            print("🧹 CLEANUP: Stopping blindspot detection...")
            from app.services.camera_manager import force_nuke_manager
            force_nuke_manager(camera_manager, 'blindspot')
            camera_manager = None
            
            # JETSON: Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            gc.collect()
            
            print("✅ CLEANUP: Blindspot cleanup complete")
            return {'status': 'success', 'message': 'Detection stopped'}
        return {'status': 'success', 'message': 'Detection was not running'}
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
