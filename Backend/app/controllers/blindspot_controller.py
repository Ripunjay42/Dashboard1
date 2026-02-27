from flask import Response, jsonify
from app.services.blindspot_detector import DualCameraManager
import threading
import traceback
import gc
import sys

# Global dual camera manager instance
camera_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG stream generators check this to exit


def _stop_other_features():
    """
    Stop other features' detector threads ONLY.
    Camera release is handled by switch_feature() in parallel with opening new cameras.
    """
    # Stop pothole
    try:
        from app.controllers import pothole_controller
        mgr = pothole_controller.camera_manager
        if mgr is not None:
            pothole_controller._generation_id += 1
            pothole_controller.camera_manager = None
            try:
                mgr.stop()
            except Exception as e:
                print(f"⚠️ Error stopping pothole during switch: {e}")
        vmgr = pothole_controller.video_manager
        if vmgr is not None:
            pothole_controller.video_manager = None
            try:
                vmgr.stop()
            except Exception:
                pass
    except Exception as e:
        print(f"⚠️ Error in _stop_other_features (pothole): {e}")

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


def start_detection(left_cam_id=0, right_cam_id=1, camera_mode='left'):
    """Start the blind spot detection with PARALLEL camera switching"""
    global camera_manager, _generation_id
    
    print(f"🚀 Starting blindspot detection - camera_mode: {camera_mode}, "
          f"left={left_cam_id}, right={right_cam_id}")
    sys.stdout.flush()
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("⚠️ Blindspot start: could not acquire operation lock")
        return {'status': 'error', 'message': 'Operation in progress. Please retry in a few seconds.'}, 409
    
    try:
        # Load detector model (singleton, fast if already loaded)
        try:
            from app.services.blindspot_detector import get_global_detector
            get_global_detector()
            print("   ✓ Blindspot detector ready")
            sys.stdout.flush()
        except Exception as e:
            print(f"❌ Failed to load blindspot detector: {e}\n{traceback.format_exc()}")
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
        
        # PARALLEL camera switch: releases old feature cameras + opens new ones simultaneously
        try:
            from app.services.camera_pool import switch_feature
            camera_map = {'blindspot_left': left_cam_id, 'blindspot_right': right_cam_id}
            cam_results = switch_feature('blindspot', camera_map)
            left_tcam = cam_results.get('blindspot_left')
            right_tcam = cam_results.get('blindspot_right')
            print(f"   Camera pool: left={'OK' if left_tcam else 'NONE'}, "
                  f"right={'OK' if right_tcam else 'NONE'}")
            sys.stdout.flush()
        except Exception as e:
            print(f"❌ Camera pool error: {e}\n{traceback.format_exc()}")
            sys.stdout.flush()
            return {'status': 'error', 'message': f'Camera pool error: {str(e)}'}, 500
        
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
            print("✅ Blindspot detection started successfully")
            sys.stdout.flush()
            return {'status': 'success', 'message': 'Detection started'}
        else:
            camera_manager = None
            print("❌ Blindspot manager.start() returned False")
            sys.stdout.flush()
            return {'status': 'error', 'message': 'Failed to start detection'}, 500
    except Exception as e:
        camera_manager = None
        print(f"❌ Blindspot start_detection exception: {e}\n{traceback.format_exc()}")
        sys.stdout.flush()
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass  # Lock wasn't held (shouldn't happen)


def stop_detection():
    """Stop the blind spot detection (threads only, cameras stay in pool)"""
    global camera_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        # Force stop even without lock (safety net)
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
            camera_manager = None  # Clear reference FIRST to prevent double-stop
            try:
                mgr.stop()  # Stop detector threads
            except Exception as e:
                print(f"⚠️ Error during blindspot stop: {e}")
        
        # Release blindspot cameras from pool so other features can use Jetson resources
        try:
            from app.services.camera_pool import release_feature_cameras
            release_feature_cameras('blindspot')
        except Exception:
            pass
        
        gc.collect()
        
        print("✅ Blindspot cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    except Exception as e:
        print(f"❌ Error in blindspot stop_detection: {e}")
        camera_manager = None
        return {'status': 'success', 'message': 'Stop completed with cleanup'}
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass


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
