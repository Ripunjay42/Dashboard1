"""
Persistent Camera Pool
======================
Opens cameras once on first use and keeps them running across feature switches.
Detectors borrow ThreadedCamera instances from the pool instead of opening/closing
their own cameras. This eliminates the 300ms-2s Jetson ISP initialization delay
when switching between Pothole / Blindspot / DMS features.

Architecture:
    Pool ──► ThreadedCamera (background grab thread, always-latest frame)
             │
             └─► Detector borrows the ThreadedCamera reference
                  ├─ Video thread: reads from ThreadedCamera → encode → SocketIO emit
                  └─ AI thread: reads from ThreadedCamera → inference → overlay/status

    Switching features only stops/starts Detector threads.
    Cameras stay open in the pool.
"""

import threading
import time
import platform
import os
import gc
import cv2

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
    with _lock:
        roles = list(_cameras.keys())
        for role in roles:
            _cleanup_role_unlocked(role)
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


# ──────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────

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
