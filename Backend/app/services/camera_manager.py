"""
Global Camera Manager for Jetson
================================
Ensures clean camera switching between different detection services.
Prevents camera resource conflicts that cause freezing/lag on Jetson.

OPTIMIZATIONS:
  - GStreamer pipelines for hardware-accelerated USB camera capture on Jetson
  - ThreadedCamera: dedicated frame grab thread → always-latest frame, zero stale reads
  - SocketIO frame/status emission helpers for real-time WebSocket push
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

# ─── WebSocket client tracking ───────────────────────────────
_ws_client_count = 0
_ws_client_lock = threading.Lock()


def ws_client_connected():
    """Call when a WebSocket client connects."""
    global _ws_client_count
    with _ws_client_lock:
        _ws_client_count += 1


def ws_client_disconnected():
    """Call when a WebSocket client disconnects."""
    global _ws_client_count
    with _ws_client_lock:
        _ws_client_count = max(0, _ws_client_count - 1)


def has_ws_clients():
    """Check if any WebSocket clients are connected."""
    with _ws_client_lock:
        return _ws_client_count > 0


def emit_ws_event(event_name, data):
    """Safely emit a SocketIO event. No-op if no clients connected or SocketIO not ready."""
    if not has_ws_clients():
        return
    try:
        from app import socketio
        socketio.emit(event_name, data)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# GStreamer Pipeline Builder (Hardware-accelerated on Jetson)
# ═══════════════════════════════════════════════════════════════

def build_gstreamer_pipeline(camera_id, width=640, height=480, fps=30, use_mjpeg=True):
    """
    Build GStreamer pipeline string for cv2.VideoCapture on Jetson.
    
    Uses v4l2src (NOT nvarguscamerasrc) for USB cameras.
    MJPEG mode: camera outputs JPEG → GStreamer decodes → BGR for OpenCV
      - Less USB bandwidth (compressed on camera)
      - Leverages Jetson hardware JPEG decoder
    Raw mode: camera outputs raw frames → GStreamer converts to BGR
      - Higher USB bandwidth but simpler pipeline
    
    Args:
        camera_id: /dev/videoN index
        width: capture width
        height: capture height
        fps: target framerate
        use_mjpeg: True for MJPEG decode pipeline (recommended for USB cameras)
    
    Returns:
        GStreamer pipeline string for cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    """
    if use_mjpeg:
        # MJPEG pipeline: camera sends compressed JPEG → HW decode → BGR
        # io-mode=2 (mmap) is fastest for V4L2. drop=true + max-buffers=1 = zero latency.
        return (
            f"v4l2src device=/dev/video{camera_id} io-mode=2 ! "
            f"image/jpeg,width={width},height={height},framerate={fps}/1 ! "
            f"jpegdec ! "
            f"videoconvert ! "
            f"video/x-raw,format=BGR ! "
            f"appsink drop=true max-buffers=1 sync=false"
        )
    else:
        # Raw pipeline: camera sends uncompressed frames → convert to BGR
        return (
            f"v4l2src device=/dev/video{camera_id} io-mode=2 ! "
            f"video/x-raw,width={width},height={height},framerate={fps}/1 ! "
            f"videoconvert ! "
            f"video/x-raw,format=BGR ! "
            f"appsink drop=true max-buffers=1 sync=false"
        )


def get_jetson_camera_pipelines(camera_id, width=640, height=480, fps=30):
    """
    Get ordered list of camera pipelines to try on Jetson.
    GStreamer MJPEG first (fastest), then GStreamer raw, then V4L2 fallback.
    
    Returns: list of (pipeline, backend) tuples
    """
    return [
        # 1. GStreamer MJPEG (hardware-accelerated, lowest latency)
        (build_gstreamer_pipeline(camera_id, width, height, fps, use_mjpeg=True), cv2.CAP_GSTREAMER),
        # 2. GStreamer raw (fallback if camera doesn't support MJPEG)
        (build_gstreamer_pipeline(camera_id, width, height, fps, use_mjpeg=False), cv2.CAP_GSTREAMER),
        # 3. V4L2 direct (proven fallback on Orin Nano)
        (camera_id, cv2.CAP_V4L2),
        # 4. CAP_ANY (auto-detect)
        (camera_id, cv2.CAP_ANY),
        # 5. Direct index (last resort)
        (camera_id, None),
    ]


# ═══════════════════════════════════════════════════════════════
# ThreadedCamera — Dedicated Frame Grab Thread
# ═══════════════════════════════════════════════════════════════

class ThreadedCamera:
    """
    Wraps cv2.VideoCapture with a dedicated background thread that
    continuously grabs frames. This ensures:
    
    1. ZERO STALE FRAMES: The internal V4L2 buffer is constantly drained,
       so read() always returns the most recent frame (not a buffered old one).
    2. NON-BLOCKING READS: The video thread never blocks on camera I/O.
       It just picks up the latest frame from memory.
    3. DECOUPLED TIMING: Camera capture runs at the camera's native FPS,
       while the video thread runs at its own pace.
    
    Drop-in usage:
        tcam = ThreadedCamera(cap)
        ret, frame = tcam.read()   # Always returns latest frame
        tcam.release()             # Stops thread + releases camera
    """
    
    def __init__(self, cap):
        self.cap = cap
        self._ret = False
        self._frame = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._stopped = False
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
    
    def _update(self):
        """Background thread: continuously grab frames from the camera."""
        while not self._stopped:
            try:
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(0.01)
                    continue
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self._lock:
                        self._ret = True
                        self._frame = frame
                        self._frame_id += 1
                else:
                    # Failed read — brief sleep to avoid CPU spin
                    time.sleep(0.001)
            except Exception:
                if self._stopped:
                    break
                time.sleep(0.01)
    
    def read(self):
        """
        Return the latest frame captured by the background thread.
        Returns (ret, frame) — frame is the SAME numpy array held by the thread.
        Caller should .copy() if it needs to modify the frame.
        """
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame
    
    @property
    def frame_id(self):
        """Monotonically increasing frame counter. Use to detect new frames."""
        with self._lock:
            return self._frame_id
    
    def isOpened(self):
        """Check if underlying camera is still open."""
        return (not self._stopped and 
                self.cap is not None and 
                self.cap.isOpened())
    
    def release(self):
        """Stop the grab thread and release the underlying camera."""
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
    
    def set(self, prop, value):
        """Delegate property set to underlying camera."""
        if self.cap:
            return self.cap.set(prop, value)
        return False
    
    def get(self, prop):
        """Delegate property get to underlying camera."""
        if self.cap:
            return self.cap.get(prop)
        return 0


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
    
    Supports both cv2.VideoCapture and ThreadedCamera objects.
    
    Args:
        cap: OpenCV VideoCapture or ThreadedCamera object
        service_name: Name of the service for logging
    
    Returns:
        None (cap is released and should be set to None by caller)
    """
    if cap is None:
        return
    
    # Handle ThreadedCamera wrapper — stops its internal thread + releases underlying cap
    if isinstance(cap, ThreadedCamera):
        try:
            cap.release()
            print(f"📷 ThreadedCamera released by: {service_name}")
        except Exception:
            print(f"⚠️ ThreadedCamera release failed for {service_name}")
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
    if not IS_JETSON:
        return True  # Windows/Linux usually don't need this
    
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


# ═══════════════════════════════════════════════════════════════
# Active Service Registry — enables cross-service instant switching
# ═══════════════════════════════════════════════════════════════
_service_registry = {}   # {'pothole': manager, 'blindspot': manager, 'dms': manager}
_registry_lock = threading.Lock()


def register_active_service(service_name, manager):
    """Register a running manager so other services can nuke it during fast switch."""
    with _registry_lock:
        _service_registry[service_name] = manager


def unregister_service(service_name):
    """Unregister a stopped service from the registry."""
    with _registry_lock:
        _service_registry.pop(service_name, None)


def nuke_all_services(except_service=None):
    """
    NON-BLOCKING nuke of ALL registered services except the requesting one.
    This is the core of fast camera switching:
      1. Signals all other managers' threads to stop
      2. Force-releases their cameras in daemon threads
      3. Releases the global camera lock if held by another service
    
    Called by each controller's start_detection() BEFORE acquiring camera lock.
    """
    with _registry_lock:
        to_nuke = [(n, m) for n, m in _service_registry.items()
                    if n != except_service and m is not None]
    
    for name, mgr in to_nuke:
        force_nuke_manager(mgr, name)
    
    # Clear nuked entries
    with _registry_lock:
        for name, _ in to_nuke:
            _service_registry[name] = None
    
    if to_nuke:
        print(f"⚡ Fast-switch: nuked {[n for n, _ in to_nuke]} for {except_service}")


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
