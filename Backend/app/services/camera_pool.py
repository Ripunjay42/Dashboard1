"""
Persistent Camera Pool — Fast-Switch Edition
=============================================
Manages USB cameras on Jetson Orin Nano with parallel release+open for fast
feature switching.

Since Jetson can only keep ~2-3 USB cameras open simultaneously (USB bandwidth
/ ISP limit), switching features requires releasing old cameras before opening
new ones.  The switch_feature() API does both IN PARALLEL using a ThreadPoolExecutor,
cutting switch latency from ~4s (sequential) to ~1.5-2s.

Architecture:
    Pool ──► ThreadedCamera (background grab thread, always-latest frame)
             │
             └─► Detector borrows the ThreadedCamera reference
                  ├─ Video thread: reads from ThreadedCamera → encode → SocketIO emit
                  └─ AI thread: reads from ThreadedCamera → inference → overlay/status

    switch_feature('blindspot', {'blindspot_left': 4, 'blindspot_right': 8})
      → releases pothole/dms cameras  }  in parallel
      → opens blindspot cameras       }
"""

import threading
import time
import platform
import os
import gc
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.services.camera_manager import (
    ThreadedCamera,
    get_jetson_camera_pipelines,
    timeout_read,
    IS_JETSON,
)

# ──────────────────────────────────────────────────────────
# Pool state
# ──────────────────────────────────────────────────────────
_cameras = {}         # role (str) → ThreadedCamera
_raw_caps = {}        # role (str) → cv2.VideoCapture (for emergency release)
_camera_ids = {}      # role (str) → camera_id (int) that was opened
_lock = threading.Lock()

# Thread pool for parallel camera open/close operations
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cam_pool")

# Track which feature currently "owns" the cameras
_active_feature = None
_switch_lock = threading.Lock()


# Camera-role mapping per feature — used to free Jetson ISP/USB resources on switch
_FEATURE_ROLES = {
    'pothole':   ['pothole_top', 'pothole_bottom'],
    'blindspot': ['blindspot_left', 'blindspot_right'],
    'dms':       ['dms'],
}


# ──────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────

def get_camera(role, camera_id):
    """
    Get a ThreadedCamera for the given role.  If the camera is not yet open
    (or died), it will be opened.  Subsequent calls return the same instance.

    Args:
        role: e.g. 'pothole_top', 'blindspot_left', 'dms'
        camera_id: /dev/videoN index (int)

    Returns:
        ThreadedCamera  or  None on failure
    """
    with _lock:
        tcam = _cameras.get(role)
        if tcam is not None and tcam.isOpened():
            return tcam
        # Camera missing or dead — need to (re)open
        # Clean up stale entry if present
        _cleanup_role_unlocked(role)

    # Open outside lock (can take ~1s on Jetson first time)
    tcam, raw_cap = _open_camera(role, camera_id)

    if tcam is not None:
        with _lock:
            # Double-check: another thread might have opened it concurrently
            existing = _cameras.get(role)
            if existing is not None and existing.isOpened():
                # Someone beat us — release our new one and return theirs
                tcam.release()
                return existing
            _cameras[role] = tcam
            _raw_caps[role] = raw_cap
            _camera_ids[role] = camera_id
    return tcam


def switch_feature(new_feature, camera_map):
    """
    FAST SWITCH: Release old feature cameras and open new ones IN PARALLEL.

    This is the primary optimization — instead of sequential release → open,
    we submit all release and open jobs to a thread pool simultaneously.
    On Jetson this cuts switch time from ~4s to ~1.5-2s.

    Args:
        new_feature: 'pothole', 'blindspot', or 'dms'
        camera_map: dict of role → camera_id,
                    e.g. {'blindspot_left': 4, 'blindspot_right': 8}

    Returns:
        dict of role → ThreadedCamera (None for cameras that failed to open)
    """
    global _active_feature

    with _switch_lock:
        old_feature = _active_feature
        _active_feature = new_feature

        start_time = time.time()

        # ── Determine which roles to release ──
        old_roles = []
        if old_feature and old_feature != new_feature:
            old_roles = _FEATURE_ROLES.get(old_feature, [])

        # ── Check which new cameras are already open (skip re-open) ──
        already_open = {}
        need_to_open = {}
        with _lock:
            for role, cam_id in camera_map.items():
                tcam = _cameras.get(role)
                if tcam is not None and tcam.isOpened() and _camera_ids.get(role) == cam_id:
                    already_open[role] = tcam
                else:
                    need_to_open[role] = cam_id

        if not need_to_open and not old_roles:
            elapsed = time.time() - start_time
            print(f"⚡ CameraPool: All cameras already open ({elapsed * 1000:.0f}ms)")
            return already_open

        # ── PARALLEL: submit release + open jobs ──
        futures = {}

        # Release old cameras that are NOT being reused by the new feature
        for role in old_roles:
            if role not in camera_map:
                futures[_executor.submit(_release_camera_sync, role)] = ('release', role)

        # Open new cameras (releases stale same-role camera first if needed)
        for role, cam_id in need_to_open.items():
            futures[_executor.submit(_release_and_open, role, cam_id)] = ('open', role)

        # ── Collect results ──
        results = dict(already_open)

        for future in as_completed(futures, timeout=12):
            op_type, role = futures[future]
            try:
                result = future.result()
                if op_type == 'open':
                    results[role] = result  # ThreadedCamera or None
            except Exception as e:
                print(f"   ❌ Parallel {op_type} failed for '{role}': {e}")
                if op_type == 'open':
                    results[role] = None

        elapsed = time.time() - start_time
        ok = sum(1 for v in results.values() if v is not None)
        total = len(camera_map)
        print(f"⚡ CameraPool: switch → {new_feature} "
              f"({ok}/{total} cameras in {elapsed:.2f}s)")
        return results


def is_open(role):
    """Check whether a camera is already open in the pool (instant)."""
    with _lock:
        tcam = _cameras.get(role)
        return tcam is not None and tcam.isOpened()


def release_camera(role):
    """Explicitly release one camera from the pool."""
    with _lock:
        _cleanup_role_unlocked(role)


def shutdown():
    """Release ALL cameras.  Called on app shutdown or /api/cleanup/force."""
    global _active_feature
    with _lock:
        roles = list(_cameras.keys())
        for role in roles:
            _cleanup_role_unlocked(role)
        _active_feature = None
    gc.collect()
    print("📷 CameraPool: All cameras released")


def get_status():
    """Return pool status dict for debugging."""
    with _lock:
        return {
            role: {
                'open': tcam.isOpened() if tcam else False,
                'camera_id': _camera_ids.get(role),
            }
            for role, tcam in _cameras.items()
        }


def get_open_roles():
    """Return list of roles that are currently open."""
    with _lock:
        return [r for r, t in _cameras.items() if t and t.isOpened()]


def release_feature_cameras(feature):
    """
    Release all cameras belonging to a feature from the pool.

    MUST be called when switching features on Jetson — the board can only keep
    ~2 USB/CSI cameras open simultaneously.  Without this, the NEW feature's
    cameras will fail to open because the OLD cameras still hold the device.
    """
    global _active_feature
    roles = _FEATURE_ROLES.get(feature, [])
    if not roles:
        return
    with _lock:
        for role in roles:
            _cleanup_role_unlocked(role)
        if _active_feature == feature:
            _active_feature = None
    print(f"📷 CameraPool: Released {feature} cameras ({', '.join(roles)})")


def get_active_feature():
    """Return the currently active feature name."""
    return _active_feature


# ──────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────

def _release_camera_sync(role):
    """Release a single camera. Used by thread pool during parallel switch."""
    with _lock:
        _cleanup_role_unlocked(role)
    return None


def _release_and_open(role, camera_id):
    """Release existing camera for a role (if any) then open a new one.
    Used by thread pool during parallel switch."""
    # Release first
    with _lock:
        _cleanup_role_unlocked(role)

    # Small delay to let USB/ISP recover after release
    time.sleep(0.05)

    # Open new camera
    tcam, raw_cap = _open_camera(role, camera_id)

    if tcam is not None:
        with _lock:
            # Double-check: another thread might have opened it concurrently
            existing = _cameras.get(role)
            if existing is not None and existing.isOpened():
                tcam.release()
                return existing
            _cameras[role] = tcam
            _raw_caps[role] = raw_cap
            _camera_ids[role] = camera_id

    return tcam


def _cleanup_role_unlocked(role):
    """Release camera for a role. Caller must hold _lock."""
    tcam = _cameras.pop(role, None)
    raw_cap = _raw_caps.pop(role, None)
    _camera_ids.pop(role, None)
    if tcam is not None:
        try:
            tcam.release()
        except Exception:
            pass
    # raw_cap is owned by ThreadedCamera — it's released inside tcam.release()
    # But if ThreadedCamera failed to release, force-close the raw cap
    if raw_cap is not None:
        try:
            if raw_cap.isOpened():
                raw_cap.release()
        except Exception:
            pass


def _open_camera(role, camera_id):
    """
    Open a single camera with platform-appropriate pipeline.
    Returns (ThreadedCamera, raw_cv2_cap) or (None, None).
    """
    print(f"📷 CameraPool: Opening '{role}' (camera_id={camera_id})...")
    start_time = time.time()

    pipelines = _get_pipelines(camera_id)

    for idx, (pipeline, backend) in enumerate(pipelines):
        try:
            if idx > 0:
                time.sleep(0.1)

            if backend is None:
                cap = cv2.VideoCapture(pipeline)
            else:
                cap = cv2.VideoCapture(pipeline, backend)

            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue

            # Configure camera properties
            _configure_cap(cap, backend)

            # Test read (timeout-protected)
            test_timeout = 2.0 if IS_JETSON else 3.0
            success = False
            for attempt in range(3):
                ret, frame = timeout_read(cap, timeout=test_timeout)
                if ret and frame is not None and frame.size > 0:
                    success = True
                    break
                time.sleep(0.05)

            if success:
                tcam = ThreadedCamera(cap)
                elapsed = time.time() - start_time
                print(f"   ✓ '{role}' opened in {elapsed:.2f}s (ThreadedCamera active)")
                return tcam, cap
            else:
                cap.release()

        except Exception as e:
            print(f"   Pipeline {idx} failed for '{role}': {e}")
            continue

    print(f"   ❌ Failed to open '{role}' (camera_id={camera_id})")
    return None, None


def _get_pipelines(camera_id):
    """Get ordered list of (pipeline, backend) tuples to try."""
    if IS_JETSON:
        return get_jetson_camera_pipelines(camera_id, width=640, height=480, fps=60)
    system = platform.system()
    if system == "Windows":
        return [(camera_id, cv2.CAP_DSHOW), (camera_id, cv2.CAP_ANY)]
    else:
        return [(camera_id, cv2.CAP_V4L2), (camera_id, cv2.CAP_ANY)]


def _configure_cap(cap, backend):
    """Apply common camera configuration."""
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if IS_JETSON:
        cap.set(cv2.CAP_PROP_FPS, 60)
    else:
        cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    except Exception:
        pass
