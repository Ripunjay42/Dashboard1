"""
Persistent Camera Resolver for Jetson
======================================
Auto-detects cameras by their DEVICE IDENTITY (vendor ID + product ID + USB port)
and resolves the correct /dev/videoN index on every boot.

PROBLEM:
  On Jetson, /dev/video indexes change on every reboot.
  USB hubs make it worse — cameras can appear in any order.

SOLUTION:
  1. Run `python scan_cameras.py` once to identify & assign roles to cameras
     → saves camera_config.json with device identity per role
  2. On every app startup, this resolver scans all /dev/video* devices,
     matches them by identity, and returns the correct current index.

  No udev rules needed. No sudo. Works with USB hubs.
  If you swap a camera, just re-run `python scan_cameras.py`.
"""

import os
import re
import json
import glob
import subprocess

# Path to saved camera config (relative to Backend/ folder)
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAMERA_CONFIG_FILE = os.path.join(_BACKEND_DIR, 'camera_config.json')

# Detect platform
_IS_JETSON = os.path.exists('/etc/nv_tegra_release')
_IS_LINUX = os.name == 'posix'  # Enable camera resolution on any Linux (Jetson, Intel NUC, etc.)

# Cache: resolved once per app startup
_resolved_cache = None


def _get_device_properties(dev_path):
    """
    Get unique identity properties for a /dev/videoN device.
    Uses udevadm to get vendor ID, product ID, serial, and USB port path.
    Works with USB hubs — each hub port has a distinct path.
    """
    props = {}
    try:
        result = subprocess.run(
            ['udevadm', 'info', '--name', dev_path, '--query=property'],
            capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.strip().split('\n'):
            if '=' in line:
                key, val = line.split('=', 1)
                props[key] = val
    except Exception:
        pass
    return props


def _get_primary_capture_devices():
    """
    Use 'v4l2-ctl --list-devices' to get one /dev/video* node per physical camera.
    Each USB camera creates 2 /dev/video* nodes (capture + metadata).
    --list-devices groups them — we take only the first /dev/video* per group.
    """
    try:
        result = subprocess.run(
            ['v4l2-ctl', '--list-devices'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return []
        
        primary_devs = []
        lines = result.stdout.strip().split('\n')
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.strip() and not line.startswith('\t') and not line.startswith(' '):
                i += 1
                first_video_dev = None
                while i < len(lines) and (lines[i].startswith('\t') or lines[i].startswith(' ')):
                    dev_path = lines[i].strip()
                    if dev_path.startswith('/dev/video') and first_video_dev is None:
                        first_video_dev = dev_path
                    i += 1
                if first_video_dev:
                    primary_devs.append(first_video_dev)
            else:
                i += 1
        
        return sorted(primary_devs)
    except Exception:
        return []


def _scan_all_cameras():
    """
    Scan all connected video capture devices and return their identities.
    Returns list of dicts with device info (one per physical camera).
    """
    cameras = []
    
    # Get one device node per physical camera
    capture_devs = _get_primary_capture_devices()
    
    if not capture_devs:
        # Fallback: probe all /dev/video*, deduplicate by ID_PATH
        seen_paths = set()
        for dev in sorted(glob.glob('/dev/video*')):
            match = re.search(r'(\d+)$', dev)
            if not match:
                continue
            dev_num = int(match.group(1))
            props = _get_device_properties(dev)
            id_path = props.get('ID_PATH', '')
            if id_path and id_path in seen_paths:
                continue
            try:
                import cv2
                cap = cv2.VideoCapture(dev_num)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret and frame is not None:
                        capture_devs.append(dev)
                        if id_path:
                            seen_paths.add(id_path)
                else:
                    cap.release()
            except Exception:
                pass
    
    for dev in capture_devs:
        match = re.search(r'(\d+)$', dev)
        if not match:
            continue
        dev_num = int(match.group(1))
        
        props = _get_device_properties(dev)
        
        camera_info = {
            'device': dev,
            'index': dev_num,
            'id_path': props.get('ID_PATH', ''),
            'vendor_id': props.get('ID_VENDOR_ID', ''),
            'model_id': props.get('ID_MODEL_ID', ''),
            'serial': props.get('ID_SERIAL_SHORT', ''),
            'vendor': props.get('ID_VENDOR', 'unknown'),
            'model': props.get('ID_MODEL', 'unknown'),
            'id_serial': props.get('ID_SERIAL', ''),
        }
        cameras.append(camera_info)
    
    return cameras


def _match_camera(saved_cam, current_cameras):
    """
    Find the current /dev/videoN device that matches a saved camera identity.
    
    Matching priority:
    1. Exact match: same ID_PATH (physical USB port) — most reliable
    2. Same vendor_id + model_id + serial — works if camera moved to different port
    3. Same vendor_id + model_id — works if camera has no serial (common with cheap cams)
    """
    saved_path = saved_cam.get('id_path', '')
    saved_vendor = saved_cam.get('vendor_id', '')
    saved_model = saved_cam.get('model_id', '')
    saved_serial = saved_cam.get('serial', '')
    
    # Priority 1: Exact USB port path match (best for USB hubs)
    if saved_path:
        for cam in current_cameras:
            if cam['id_path'] == saved_path:
                return cam
    
    # Priority 2: vendor + model + serial (camera moved to different port)
    if saved_vendor and saved_model and saved_serial:
        for cam in current_cameras:
            if (cam['vendor_id'] == saved_vendor and 
                cam['model_id'] == saved_model and
                cam['serial'] == saved_serial):
                return cam
    
    # Priority 3: vendor + model only (no serial, but unique camera type)
    # Only use this if there's exactly ONE camera with this vendor+model
    if saved_vendor and saved_model:
        matches = [c for c in current_cameras 
                   if c['vendor_id'] == saved_vendor and c['model_id'] == saved_model]
        if len(matches) == 1:
            return matches[0]
    
    return None


def resolve_camera_id(role, fallback_id):
    """
    Resolve a camera role to its current /dev/videoN index.
    
    Reads saved camera_config.json, scans current devices,
    matches by device identity, returns the correct index.
    
    Args:
        role: Camera role ('pothole_top', 'pothole_bottom', 
              'blindspot_left', 'blindspot_right', 'dms')
        fallback_id: Default index to use if no config or no match
    
    Returns:
        int: The correct /dev/videoN index for this role
    """
    if not _IS_LINUX:
        return fallback_id
    
    global _resolved_cache
    
    # Use cache if already resolved this session
    if _resolved_cache is not None:
        if role in _resolved_cache:
            return _resolved_cache[role]
        return fallback_id
    
    # First call — resolve all cameras at once
    _resolved_cache = _resolve_all()
    
    if role in _resolved_cache:
        return _resolved_cache[role]
    
    print(f"📷 Camera '{role}': No match found, using fallback index {fallback_id}")
    return fallback_id


def _resolve_all():
    """Resolve all camera roles at once. Returns dict of role → index."""
    resolved = {}
    
    if not os.path.exists(CAMERA_CONFIG_FILE):
        print("⚠️  No camera_config.json found.")
        print("   Run: python scan_cameras.py")
        print("   to set up persistent camera mapping.")
        return resolved
    
    try:
        with open(CAMERA_CONFIG_FILE, 'r') as f:
            config = json.load(f)
    except Exception as e:
        print(f"⚠️  Error reading camera_config.json: {e}")
        return resolved
    
    saved_cameras = config.get('cameras', {})
    if not saved_cameras:
        return resolved
    
    # Scan currently connected cameras
    current_cameras = _scan_all_cameras()
    if not current_cameras:
        print("⚠️  No cameras detected on this system")
        return resolved
    
    print("\n" + "=" * 60)
    print("  🔍 Auto-resolving camera indexes...")
    print("=" * 60)
    
    used_indexes = set()  # Track which indexes are already claimed
    
    for role, saved_cam in saved_cameras.items():
        matched = _match_camera(saved_cam, current_cameras)
        
        if matched and matched['index'] not in used_indexes:
            resolved[role] = matched['index']
            used_indexes.add(matched['index'])
            print(f"  ✅ {role:20s} → /dev/video{matched['index']}  "
                  f"(matched by {_match_method(saved_cam, matched)})")
        elif matched:
            # Matched but index already used — conflict
            print(f"  ⚠️  {role:20s} → conflict (video{matched['index']} already assigned)")
        else:
            print(f"  ❌ {role:20s} → NOT FOUND (camera disconnected or changed?)")
    
    print("=" * 60)
    
    if len(resolved) < len(saved_cameras):
        missing = set(saved_cameras.keys()) - set(resolved.keys())
        print(f"\n  ⚠️  {len(missing)} camera(s) not matched: {', '.join(missing)}")
        print("     Run: python scan_cameras.py   to reconfigure")
    else:
        print(f"\n  ✅ All {len(resolved)} cameras resolved successfully!")
    
    print("")
    return resolved


def _match_method(saved_cam, matched_cam):
    """Return a human-readable description of how a camera was matched."""
    if saved_cam.get('id_path') and saved_cam['id_path'] == matched_cam['id_path']:
        return "USB port"
    if (saved_cam.get('serial') and saved_cam['serial'] == matched_cam['serial']):
        return "serial number"
    return "vendor+model"


def get_all_camera_mappings():
    """
    Get all camera mappings for debugging/status display.
    Returns dict: {role: {'index': int, 'source': str, ...}}
    """
    from app.config import Config
    
    fallbacks = {
        'pothole_top': Config.TOP_CAMERA_ID,
        'pothole_bottom': Config.BOTTOM_CAMERA_ID,
        'blindspot_left': Config.LEFT_CAMERA_ID,
        'blindspot_right': Config.RIGHT_CAMERA_ID,
        'dms': Config.DMS_CAMERA_ID,
    }
    
    global _resolved_cache
    if _resolved_cache is None and _IS_LINUX:
        _resolved_cache = _resolve_all()
    
    mappings = {}
    for role, fallback_id in fallbacks.items():
        if _resolved_cache and role in _resolved_cache:
            mappings[role] = {
                'index': _resolved_cache[role],
                'source': 'auto_resolved',
            }
        else:
            mappings[role] = {
                'index': fallback_id,
                'source': 'config_fallback',
            }
    
    return mappings


def clear_cache():
    """Clear resolved cache — forces re-scan on next resolve call."""
    global _resolved_cache
    _resolved_cache = None
