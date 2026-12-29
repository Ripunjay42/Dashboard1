from flask import Response, jsonify
from app.services.dms_detector import DMSStreamManager
import threading
import traceback
import gc
import sys

# Global DMS stream manager instance
dms_manager = None
_operation_lock = threading.Lock()  # Prevent concurrent start/stop operations
_generation_id = 0  # Incremented on each start - stale MJPEG generators exit when this changes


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


def start_detection(camera_id):
    """Start the DMS detection with camera pool (near-instant switching)"""
    global dms_manager, _generation_id
    
    print(f"🚀 Starting DMS detection - camera_id: {camera_id}")
    sys.stdout.flush()
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        print("⚠️ DMS start: could not acquire operation lock")
        return {'status': 'error', 'message': 'Operation in progress. Please retry in a few seconds.'}, 409
    
    try:
        # Stop other features' detection threads (no camera release here)
        _stop_other_features()
        
        # Stop our own previous session
        if dms_manager is not None:
            _generation_id += 1
            old_mgr = dms_manager
            dms_manager = None
            try:
                old_mgr.stop()
            except Exception:
                pass
        
        # PARALLEL camera switch: releases old feature cameras + opens new ones simultaneously
        try:
            from app.services.camera_pool import switch_feature
            cam_results = switch_feature('dms', {'dms': camera_id})
            tcam = cam_results.get('dms')
            print(f"   Camera pool: dms={'OK' if tcam else 'NONE'}")
            sys.stdout.flush()
        except Exception as e:
            print(f"❌ Camera pool error: {e}\n{traceback.format_exc()}")
            sys.stdout.flush()
            return {'status': 'error', 'message': f'Camera pool error: {str(e)}'}, 500
        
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
            try:   # stream frames + driver-behaviour JSON to the HPC digital twin
                from app.services import live_uplink
                live_uplink.start_for_dms(manager)
            except Exception as e:
                print(f"⚠️ Live uplink not started: {e}")
            print("✅ DMS detection started successfully")
            sys.stdout.flush()
            return {'status': 'success', 'message': 'DMS detection started'}
        else:
            dms_manager = None
            print("❌ DMS manager.start() returned False")
            sys.stdout.flush()
            return {'status': 'error', 'message': 'Failed to start DMS detection'}, 500
    except Exception as e:
        dms_manager = None
        print(f"❌ DMS start_detection exception: {e}\n{traceback.format_exc()}")
        sys.stdout.flush()
        return {'status': 'error', 'message': str(e)}, 500
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass


def stop_detection():
    """Stop the DMS detection (threads only, cameras stay in pool)"""
    global dms_manager, _generation_id
    
    # Kill MJPEG generators immediately so Flask threads free up
    _generation_id += 1
    try:
        from app.services import live_uplink
        live_uplink.stop_uplink()
    except Exception:
        pass
    
    # Prevent concurrent start/stop operations - wait up to 5 seconds
    if not _operation_lock.acquire(blocking=True, timeout=5.0):
        mgr = dms_manager
        if mgr is not None:
            dms_manager = None
            try:
                mgr.stop()
            except Exception:
                pass
        return {'status': 'success', 'message': 'Stop operation in progress'}
    
    try:
        mgr = dms_manager
        if mgr is not None:
            dms_manager = None  # Clear reference FIRST
            try:
                mgr.stop()  # Stop detector threads
            except Exception as e:
                print(f"⚠️ Error during DMS stop: {e}")
        
        # Release DMS camera from pool so other features can use Jetson resources
        try:
            from app.services.camera_pool import release_feature_cameras
            release_feature_cameras('dms')
        except Exception:
            pass
        
        gc.collect()
        
        print("✅ DMS cleanup complete")
        return {'status': 'success', 'message': 'Detection stopped'}
    except Exception as e:
        print(f"❌ Error in DMS stop_detection: {e}")
        dms_manager = None
        return {'status': 'success', 'message': 'Stop completed with cleanup'}
    finally:
        try:
            _operation_lock.release()
        except RuntimeError:
            pass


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
