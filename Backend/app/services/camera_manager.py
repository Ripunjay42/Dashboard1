"""
Global Camera Manager for Jetson
================================
Ensures clean camera switching between different detection services.
Prevents camera resource conflicts that cause freezing/lag on Jetson.
"""

import threading
import time
import gc
import os
import cv2

# Global lock for camera operations - prevents multiple services from 
# fighting over camera resources
_camera_lock = threading.Lock()
_active_service = None  # Track which service is using cameras
_lock_holder_lock = threading.Lock()  # Protect _active_service reads/writes

# Detect Jetson
IS_JETSON = os.path.exists('/etc/nv_tegra_release')


def acquire_camera_lock(service_name, timeout=5.0):
    """
    Acquire the global camera lock before opening any camera.
    
    Args:
        service_name: Name of the service requesting cameras (e.g., 'pothole', 'blindspot', 'dms')
        timeout: Maximum time to wait for lock
    
    Returns:
        True if lock acquired, False otherwise
    """
    global _active_service
    
    acquired = _camera_lock.acquire(timeout=timeout)
    if acquired:
        with _lock_holder_lock:
            _active_service = service_name
        print(f"🔒 Camera lock acquired by: {service_name}")
    else:
        with _lock_holder_lock:
            current_holder = _active_service
        print(f"⚠️ Failed to acquire camera lock for {service_name} (held by {current_holder})")
    
    return acquired


def release_camera_lock(service_name):
    """
    Release the global camera lock after closing cameras.
    This is idempotent - safe to call multiple times.
    
    Args:
        service_name: Name of the service releasing cameras
    """
    global _active_service
    
    with _lock_holder_lock:
        current_holder = _active_service
        
        # Only release if this service holds the lock
        if current_holder == service_name:
            _active_service = None
            try:
                _camera_lock.release()
                print(f"🔓 Camera lock released by: {service_name}")
            except RuntimeError:
                # Lock wasn't held - shouldn't happen but handle gracefully
                print(f"⚠️ Lock already released when {service_name} tried to release")
        elif current_holder is None:
            # Lock already released - this is OK (idempotent)
            pass
        else:
            # Different service holds the lock - this is a bug
            print(f"⚠️ {service_name} tried to release lock held by {current_holder}")


def force_release_camera(cap, service_name="unknown"):
    """
    Force release a camera with proper cleanup for Jetson.
    CRITICAL: Must NEVER block - uses timeout-protected release.
    On stuck cameras, cap.grab()/cap.release() can block at the V4L2 kernel level.
    
    Args:
        cap: OpenCV VideoCapture object
        service_name: Name of the service for logging
    
    Returns:
        None (cap is released and should be set to None by caller)
    """
    if cap is None:
        return
    
    # DO NOT call cap.grab() here - if the camera is stuck, grab() will block
    # indefinitely at the kernel level, which is exactly why we're force-releasing.
    
    # Release in a daemon thread with timeout (in case release() itself blocks
    # due to V4L2 STREAMOFF ioctl hanging on a stuck USB camera)
    def _do_release():
        try:
            cap.release()
        except Exception:
            pass
    
    release_thread = threading.Thread(target=_do_release, daemon=True)
    release_thread.start()
    release_thread.join(timeout=1.0)
    
    if release_thread.is_alive():
        print(f"⚠️ Camera release timed out for {service_name} - abandoned (daemon thread)")
    else:
        print(f"📷 Camera released by: {service_name}")


def timeout_read(cap, timeout=3.0):
    """
    Read a frame from camera with timeout protection.
    Prevents cap.read() from blocking forever when a V4L2 device is stuck
    (e.g., old unreleased cap still holds STREAMON on the same device).
    
    Returns (ret, frame) tuple, with (False, None) on timeout.
    """
    result = [False, None]
    
    def _do_read():
        try:
            ret, frame = cap.read()
            result[0] = ret
            result[1] = frame
        except Exception:
            pass
    
    t = threading.Thread(target=_do_read, daemon=True)
    t.start()
    t.join(timeout=timeout)
    
    if t.is_alive():
        print(f"⚠️ Camera test-read timed out after {timeout}s (device may be stuck)")
        return False, None
    
    return result[0], result[1]


def wait_for_camera_ready(camera_id, max_wait=2.0):
    """
    Wait for a camera to become available after another service released it.
    
    Args:
        camera_id: Camera index to check
        max_wait: Maximum time to wait in seconds
    
    Returns:
        True if camera is ready, False if timeout
    """
    if not IS_JETSON and os.name != 'posix':
        return True  # Windows usually doesn't need this
    
    start_time = time.time()
    while time.time() - start_time < max_wait:
        try:
            # Quick test open
            test_cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
            if test_cap.isOpened():
                test_cap.release()
                gc.collect()
                time.sleep(0.1)
                return True
            test_cap.release()
        except:
            pass
        time.sleep(0.1)
    
    return False


def force_nuke_manager(manager, service_name):
    """
    NON-BLOCKING emergency kill of a camera manager.
    
    Unlike manager.stop() which waits for thread joins and can hang,
    this just signals stop + force-releases cameras in daemon threads.
    This mimics what happens during browser refresh:
    - Old threads are abandoned (daemon threads die on their own)
    - Camera caps are released in background
    - Camera lock is freed immediately
    
    Used by self-healing /start to nuke stuck sessions.
    """
    if manager is None:
        return
    
    # STEP 1: Signal all threads to stop (instant, non-blocking)
    try:
        if hasattr(manager, '_stop_event'):
            manager._stop_event.set()
        if hasattr(manager, 'running'):
            manager.running = False
        if hasattr(manager, 'active'):
            manager.active = False
        if hasattr(manager, 'is_running'):
            manager.is_running = False
    except Exception as e:
        print(f"⚠️ Nuke signal error for {service_name}: {e}")
    
    # STEP 2: Force-release all camera caps in daemon threads (non-blocking)
    # These are the attrs used across blindspot/pothole/dms detectors
    cap_attrs = ['left_cap', 'right_cap', 'top_cap', 'bottom_cap', 'cap']
    for attr in cap_attrs:
        try:
            cap = getattr(manager, attr, None)
            if cap is not None:
                force_release_camera(cap, f"{service_name}-{attr}")
                setattr(manager, attr, None)
        except Exception:
            pass
    
    # STEP 3: Release camera lock (instant)
    release_camera_lock(service_name)
    
    print(f"💥 Nuked {service_name} manager (non-blocking)")


def cleanup_all_cameras():
    """
    Emergency cleanup - release all camera resources.
    Call this if switching gets stuck.
    This is idempotent - safe to call multiple times.
    """
    global _active_service
    
    print("🧹 Emergency camera cleanup...")
    
    # Safely release the lock if held
    with _lock_holder_lock:
        if _active_service is not None:
            previous_holder = _active_service
            _active_service = None
            try:
                _camera_lock.release()
                print(f"🔓 Emergency: Camera lock released (was held by {previous_holder})")
            except RuntimeError:
                print("⚠️ Lock release failed in emergency cleanup (already released)")
        else:
            # Check if lock is held without _active_service being set (corrupted state)
            if _camera_lock.locked():
                try:
                    _camera_lock.release()
                    print("🔓 Emergency: Released orphaned camera lock")
                except RuntimeError:
                    pass
            else:
                print("ℹ️ Camera lock already released")
    
    # Force garbage collection
    gc.collect()
    
    if IS_JETSON:
        time.sleep(0.2)
        gc.collect()
    
    print("✓ Emergency cleanup complete")
