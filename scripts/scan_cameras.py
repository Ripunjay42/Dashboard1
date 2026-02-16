#!/usr/bin/env python3
"""
Camera Scanner & Configuration Tool
=====================================
Scans all connected cameras, shows their identity info,
and lets you assign roles (pothole_top, blindspot_left, etc.)

Saves to camera_config.json — the backend reads this on every
startup to auto-resolve the correct /dev/videoN index.

USAGE:
  python scan_cameras.py

  Run this:
  - Once after first setup
  - Whenever you swap/replace a camera
  - Whenever you move a camera to a different USB port

  Normal reboots do NOT need re-scanning — the backend
  auto-resolves using saved device identity.
"""

import os
import sys
import json
import re
import glob
import subprocess
import platform

# Config file path (saved in scripts/ folder for portability)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, 'camera_config.json')

ROLES = {
    '1': ('pothole_top', 'Pothole Top Camera (road surface)'),
    '2': ('pothole_bottom', 'Pothole Bottom Camera (undercarriage)'),
    '3': ('blindspot_left', 'Blind Spot Left Camera'),
    '4': ('blindspot_right', 'Blind Spot Right Camera'),
    '5': ('dms', 'DMS Camera (driver-facing)'),
}


def is_jetson():
    return os.path.exists('/etc/nv_tegra_release')


def get_device_properties(dev_path):
    """Get device identity using udevadm (Linux/Jetson only)"""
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


def scan_cameras():
    """Scan all connected video capture devices"""
    cameras = []
    
    if platform.system() == 'Windows':
        # Windows: just probe camera indexes 0-9
        import cv2
        print("  (Windows mode — using OpenCV probe)")
        for idx in range(10):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    cameras.append({
                        'device': f'camera_{idx}',
                        'index': idx,
                        'id_path': f'windows_cam_{idx}',
                        'vendor_id': '',
                        'model_id': '',
                        'serial': '',
                        'vendor': 'Windows Camera',
                        'model': f'Camera {idx}',
                        'id_serial': '',
                        'resolution': f'{w}x{h}',
                    })
                cap.release()
        return cameras
    
    # Linux/Jetson: scan /dev/video* with udevadm
    video_devices = sorted(glob.glob('/dev/video*'))
    if not video_devices:
        print("  [!] No /dev/video* devices found.")
        print("      - Check if cameras are connected")
        print("      - Run: ls -la /dev/video*")
        print("      - Check permissions: groups (should include 'video')")
        return cameras
    
    print(f"  Found {len(video_devices)} /dev/video* device(s), scanning...")
    
    # Import OpenCV for fallback verification
    try:
        import cv2
        opencv_available = True
    except ImportError:
        opencv_available = False
        print("  [!] OpenCV not available, using v4l2-ctl only")
    
    for dev in video_devices:
        match = re.search(r'(\d+)$', dev)
        if not match:
            continue
        dev_num = int(match.group(1))
        
        # Only even-numbered devices (capture nodes on Jetson)
        if dev_num % 2 != 0:
            continue
        
        # Try v4l2-ctl first (works on most Jetsons)
        is_capture_device = False
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', dev, '--all'],
                capture_output=True, text=True, timeout=5
            )
            if 'Video Capture' in result.stdout:
                is_capture_device = True
                print(f"  {dev} verified with v4l2-ctl")
        except Exception:
            pass
        
        # Fallback to OpenCV if v4l2-ctl didn't work
        if not is_capture_device and opencv_available:
            try:
                cap = cv2.VideoCapture(dev_num, cv2.CAP_V4L2)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret and frame is not None:
                        is_capture_device = True
                        print(f"  {dev} verified with OpenCV")
            except Exception:
                pass
        
        if not is_capture_device:
            continue
        
        # Get device properties from udevadm
        props = get_device_properties(dev)
        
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


def display_cameras(cameras):
    """Display detected cameras"""
    print(f"\n  Found {len(cameras)} camera(s):\n")
    
    for i, cam in enumerate(cameras):
        idx = cam['index']
        print(f"  {'─' * 50}")
        print(f"  Camera #{i+1}  —  {cam['device']}  (index {idx})")
        print(f"     Vendor:    {cam.get('vendor', 'unknown')}")
        print(f"     Model:     {cam.get('model', 'unknown')}")
        
        vid = cam.get('vendor_id', '')
        pid = cam.get('model_id', '')
        if vid and pid:
            print(f"     ID:        {vid}:{pid}")
        
        serial = cam.get('serial', '')
        if serial:
            print(f"     Serial:    {serial}")
        
        id_path = cam.get('id_path', '')
        if id_path:
            # Shorten the path for display
            short_path = id_path
            if len(short_path) > 50:
                short_path = '...' + short_path[-47:]
            print(f"     USB Port:  {short_path}")
        
        res = cam.get('resolution', '')
        if res:
            print(f"     Resolution: {res}")
    
    print(f"  {'─' * 50}")


def assign_roles(cameras):
    """Interactive role assignment"""
    print("\n  Available roles:")
    for key, (role, desc) in ROLES.items():
        print(f"    {key}) {role:20s} — {desc}")
    print(f"    s) skip                  — Don't assign")
    print()
    
    assignments = {}
    assigned_roles = {}  # role → camera index (to detect duplicates)
    
    for i, cam in enumerate(cameras):
        print(f"  Camera #{i+1}: {cam['device']} ({cam.get('vendor', '?')} {cam.get('model', '?')})")
        
        while True:
            choice = input("    Assign role [1-5, s=skip]: ").strip().lower()
            
            if choice == 's':
                print("    [SKIP] Skipped\n")
                break
            
            if choice in ROLES:
                role_name, role_desc = ROLES[choice]
                
                # Check duplicate
                if role_name in assigned_roles:
                    prev_cam = assigned_roles[role_name]
                    print(f"    [!] '{role_name}' already assigned to Camera #{prev_cam+1}")
                    confirm = input("    Reassign? [y/n]: ").strip().lower()
                    if confirm != 'y':
                        continue
                
                assignments[role_name] = cam
                assigned_roles[role_name] = i
                print(f"    [OK] Assigned as: {role_name}\n")
                break
            else:
                print("    [ERROR] Invalid. Enter 1-5 or s.")
    
    return assignments


def save_config(assignments):
    """Save camera assignments to camera_config.json"""
    config = {
        '_comment': 'Auto-generated by scan_cameras.py. DO NOT edit manually.',
        '_usage': 'Run "python scan_cameras.py" to reconfigure.',
        'cameras': {}
    }
    
    for role, cam in assignments.items():
        config['cameras'][role] = {
            'id_path': cam.get('id_path', ''),
            'vendor_id': cam.get('vendor_id', ''),
            'model_id': cam.get('model_id', ''),
            'serial': cam.get('serial', ''),
            'vendor': cam.get('vendor', ''),
            'model': cam.get('model', ''),
            'id_serial': cam.get('id_serial', ''),
            'original_index': cam.get('index', -1),
        }
    
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=2)
    
    return CONFIG_FILE


def load_existing_config():
    """Load and display existing config if present"""
    if not os.path.exists(CONFIG_FILE):
        return None
    
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
        return config
    except Exception:
        return None


def main():
    print()
    print("=" * 58)
    print("  Camera Scanner & Configuration Tool")
    print("=" * 58)
    
    # Show existing config
    existing = load_existing_config()
    if existing and existing.get('cameras'):
        print("\n  Existing configuration:")
        for role, cam in existing['cameras'].items():
            vid = cam.get('vendor_id', '?')
            pid = cam.get('model_id', '?')
            name = f"{cam.get('vendor', '?')} {cam.get('model', '?')}"
            print(f"     {role:20s} → {vid}:{pid}  ({name})")
        print()
        confirm = input("  Reconfigure? [y/n]: ").strip().lower()
        if confirm != 'y':
            print("\n  Keeping existing configuration. Bye!\n")
            return
    
    # Scan cameras
    print("\n  Scanning for connected cameras...")
    cameras = scan_cameras()
    
    if not cameras:
        print("\n  [ERROR] No cameras found!")
        print("     Make sure cameras are plugged in and try again.\n")
        sys.exit(1)
    
    display_cameras(cameras)
    
    # Assign roles
    print()
    assignments = assign_roles(cameras)
    
    if not assignments:
        print("  [ERROR] No roles assigned. Nothing saved.\n")
        sys.exit(1)
    
    # Save
    path = save_config(assignments)
    
    print()
    print("=" * 58)
    print("  Configuration Saved!")
    print("=" * 58)
    print(f"\n  File: {path}")
    print(f"\n  Saved {len(assignments)} camera mapping(s):")
    for role, cam in assignments.items():
        print(f"     {role:20s} → {cam['device']} ({cam.get('vendor','?')} {cam.get('model','?')})")
    
    print()
    print("  Now when you reboot, the backend will auto-detect")
    print("  the correct /dev/videoN index for each camera.")
    print()
    print("  To reconfigure: python scan_cameras.py")
    print()


if __name__ == '__main__':
    main()
