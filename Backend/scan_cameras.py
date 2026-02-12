#!/usr/bin/env python3
"""
Camera Scanner & Configuration Tool
=====================================
Scans all connected cameras, shows their identity info,
and lets you assign roles (pothole_top, blindspot_left, etc.)

Saves to camera_config.json — the backend reads this on every
startup to auto-resolve the correct /dev/videoN index.

USAGE:
  python scan_cameras.py              # Interactive mode
  python scan_cameras.py --auto       # Auto-assign cameras in order
  python scan_cameras.py --show       # Preview each camera feed
  python scan_cameras.py --list       # Just list detected cameras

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

# Config file path (saved in Backend/ folder alongside this script)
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


def _get_primary_capture_devices():
    """
    Use 'v4l2-ctl --list-devices' to get one /dev/video* node per physical camera.
    
    Output format:
        Camera Name (usb-xxxx):
            /dev/video0
            /dev/video1
        
    We take only the FIRST /dev/video* per group (the capture node).
    The second is typically a metadata node.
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
            # Camera header line (not indented, ends with ':')
            if line.strip() and not line.startswith('\t') and not line.startswith(' '):
                # Next lines are device nodes (indented with tab or spaces)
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
    except FileNotFoundError:
        return []
    except Exception:
        return []


def _opencv_probe_devices():
    """
    Fallback: probe /dev/video* devices with OpenCV when v4l2-ctl is not available.
    Uses udevadm ID_PATH to deduplicate (same physical camera = same ID_PATH).
    """
    import cv2
    seen_paths = set()
    devices = []
    
    for dev in sorted(glob.glob('/dev/video*')):
        match = re.search(r'(\d+)$', dev)
        if not match:
            continue
        dev_num = int(match.group(1))
        
        # Check udevadm ID_PATH to skip duplicate nodes from same camera
        props = get_device_properties(dev)
        id_path = props.get('ID_PATH', '')
        if id_path and id_path in seen_paths:
            continue  # Already found this physical camera
        
        try:
            cap = cv2.VideoCapture(dev_num)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    devices.append(dev)
                    if id_path:
                        seen_paths.add(id_path)
            else:
                cap.release()
        except Exception:
            pass
    
    return devices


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
    
    # Linux/Jetson/NUC: Use v4l2-ctl --list-devices to get ONE node per physical camera
    # Each USB camera creates 2 /dev/video* nodes (capture + metadata).
    # --list-devices groups them by physical camera — we take only the first node per group.
    capture_devs = _get_primary_capture_devices()
    
    if capture_devs:
        print(f"  Primary capture devices: {[os.path.basename(d) for d in capture_devs]}")
    else:
        # Fallback: probe all /dev/video* with OpenCV
        print("  ⚠️  v4l2-ctl --list-devices failed, falling back to OpenCV probe...")
        capture_devs = _opencv_probe_devices()
        print(f"  OpenCV found devices: {[os.path.basename(d) for d in capture_devs]}")
    
    for dev in capture_devs:
        match = re.search(r'(\d+)$', dev)
        if not match:
            continue
        dev_num = int(match.group(1))
        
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
        print(f"  📹 Camera #{i+1}  —  {cam['device']}  (index {idx})")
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
                print("    ⏭️  Skipped\n")
                break
            
            if choice in ROLES:
                role_name, role_desc = ROLES[choice]
                
                # Check duplicate
                if role_name in assigned_roles:
                    prev_cam = assigned_roles[role_name]
                    print(f"    ⚠️  '{role_name}' already assigned to Camera #{prev_cam+1}")
                    confirm = input("    Reassign? [y/n]: ").strip().lower()
                    if confirm != 'y':
                        continue
                
                assignments[role_name] = cam
                assigned_roles[role_name] = i
                print(f"    ✅ Assigned as: {role_name}\n")
                break
            else:
                print("    ❌ Invalid. Enter 1-5 or s.")
    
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


def auto_assign(cameras):
    """Automatically assign cameras to roles in order of detection"""
    role_order = [
        ('pothole_top', 'Pothole Top Camera (road surface)'),
        ('pothole_bottom', 'Pothole Bottom Camera (undercarriage)'),
        ('blindspot_left', 'Blind Spot Left Camera'),
        ('blindspot_right', 'Blind Spot Right Camera'),
        ('dms', 'DMS Camera (driver-facing)'),
    ]
    
    assignments = {}
    for i, cam in enumerate(cameras):
        if i >= len(role_order):
            print(f"  ⏭️  Camera #{i+1} ({cam['device']}) — no more roles, skipping")
            break
        role_name, role_desc = role_order[i]
        assignments[role_name] = cam
        print(f"  ✅ Camera #{i+1} ({cam['device']}) → {role_name}")
    
    return assignments


def show_cameras(cameras):
    """Preview each camera feed using OpenCV — press any key for next camera"""
    try:
        import cv2
    except ImportError:
        print("  ❌ OpenCV not installed. Run: pip install opencv-python")
        return
    
    print("\n  📺 Camera Preview — press any key for next, 'q' to quit\n")
    
    for i, cam in enumerate(cameras):
        idx = cam['index']
        name = f"Camera #{i+1}: {cam['device']} ({cam.get('vendor', '?')} {cam.get('model', '?')})"
        print(f"  Showing: {name}")
        
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            print(f"  ❌ Could not open camera {idx}")
            continue
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"  ❌ Could not read from camera {idx}")
                break
            
            # Add label to frame
            cv2.putText(frame, f"Camera #{i+1} - /dev/video{idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"{cam.get('vendor', '?')} {cam.get('model', '?')}", (10, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press any key for next, 'q' to quit", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('Camera Preview', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key != 255:  # any other key
                break
        
        cap.release()
    
    cv2.destroyAllWindows()
    print("  ✅ Preview done\n")


def main():
    # Parse CLI args
    args = sys.argv[1:]
    auto_mode = '--auto' in args
    show_mode = '--show' in args
    list_mode = '--list' in args
    
    print()
    print("=" * 58)
    print("  Camera Scanner & Configuration Tool")
    print("=" * 58)
    
    if not auto_mode:
        # Show existing config
        existing = load_existing_config()
        if existing and existing.get('cameras'):
            print("\n  📋 Existing configuration:")
            for role, cam in existing['cameras'].items():
                vid = cam.get('vendor_id', '?')
                pid = cam.get('model_id', '?')
                orig_idx = cam.get('original_index', '?')
                name = f"{cam.get('vendor', '?')} {cam.get('model', '?')}"
                print(f"     {role:20s} → index {orig_idx}  {vid}:{pid}  ({name})")
            
            if not list_mode and not show_mode:
                print()
                confirm = input("  Reconfigure? [y/n]: ").strip().lower()
                if confirm != 'y':
                    print("\n  Keeping existing configuration. Bye!\n")
                    return
    
    # Scan cameras
    print("\n  🔍 Scanning for connected cameras...")
    cameras = scan_cameras()
    
    if not cameras:
        print("\n  ❌ No cameras found!")
        print("     Make sure cameras are plugged in and try again.\n")
        sys.exit(1)
    
    display_cameras(cameras)
    
    # Show mode — preview feeds
    if show_mode:
        show_cameras(cameras)
        if not auto_mode and not list_mode:
            return
    
    # List mode — just show cameras and exit
    if list_mode:
        print("\n  (List mode — not saving any configuration)\n")
        return
    
    # Auto mode or interactive
    print()
    if auto_mode:
        print("  🤖 Auto-assign mode — assigning cameras in detection order:\n")
        assignments = auto_assign(cameras)
    else:
        assignments = assign_roles(cameras)
    
    if not assignments:
        print("  ❌ No roles assigned. Nothing saved.\n")
        sys.exit(1)
    
    # Save
    path = save_config(assignments)
    
    print()
    print("=" * 58)
    print("  ✅ Configuration Saved!")
    print("=" * 58)
    print(f"\n  📁 File: {path}")
    print(f"\n  Saved {len(assignments)} camera mapping(s):")
    for role, cam in assignments.items():
        print(f"     {role:20s} → {cam['device']} (index {cam['index']}) ({cam.get('vendor','?')} {cam.get('model','?')})")
    
    print()
    print("  Now when you start the backend, it will auto-detect")
    print("  the correct /dev/videoN index for each camera.")
    print()
    print("  🔄 To reconfigure: python scan_cameras.py")
    print("  🤖 Auto-assign:    python scan_cameras.py --auto")
    print("  📺 Preview feeds:  python scan_cameras.py --show")
    print()


if __name__ == '__main__':
    main()
