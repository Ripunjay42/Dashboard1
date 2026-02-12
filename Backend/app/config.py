import os
import platform

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # Detect if running on Jetson device
    IS_JETSON = os.path.exists('/etc/nv_tegra_release') or 'jetson' in platform.processor().lower()
    
    # Pothole detection model paths (platform-specific)
    if IS_JETSON:
        # PyTorch model for Jetson (UNetResNet50)
        # MODEL_PATH = os.environ.get('MODEL_PATH') or '/home/cdac/Desktop/mlmodels/retrained_best_model_v5.pth'
        MODEL_PATH = os.environ.get('MODEL_PATH') or '/home/intel2/Desktop/ml_models/retrained_best_model_v5.pth'
    else:
        # PyTorch model for Windows/Linux (UNetResNet50)
        MODEL_PATH = os.environ.get('MODEL_PATH') or '/home/intel2/Desktop/ml_models/retrained_best_model_v5.pth'
    # YOLO model paths for blind spot detection (platform-specific)
    if IS_JETSON:
        # TensorRT engine for Jetson (optimized)
        YOLO_MODEL_PATH = os.environ.get('YOLO_MODEL_PATH') or 'yolov8n.pt'
    else:
        # PyTorch model for Windows/Linux
        YOLO_MODEL_PATH = os.environ.get('YOLO_MODEL_PATH') or 'yolov8n.pt'  # Will use from Backend/ folder
    
    # Camera configuration
    #  On Jetson, USB cameras use indices 0, 2, 4, 6, 8 (not 0, 1, 2, 3, 4)
    #  Each camera creates 2 device nodes (/dev/video0+1, /dev/video2+3, etc.)
    #
    # PERSISTENT CAMERA MAPPING (auto-resolves on every boot):
    #   Camera indexes change on every Jetson reboot, especially with USB hubs.
    #   Run `python scan_cameras.py` once to identify & assign roles to cameras.
    #   The app will auto-detect the correct /dev/videoN index on every startup.
    #   If you swap/replace a camera, just re-run `python scan_cameras.py`.
    
    # Default fallback camera IDs (used when camera_config.json is not set up)
    # On Jetson: USB cameras use even indices 0, 2, 4, 6, 8
    # On Intel NUC / generic Linux: cameras use sequential indices 0, 1, 2, 3, 4
    if IS_JETSON:
        TOP_CAMERA_ID = int(os.environ.get('TOP_CAMERA_ID', 0))      # Pothole top view
        BOTTOM_CAMERA_ID = int(os.environ.get('BOTTOM_CAMERA_ID', 2))  # Pothole bottom view
        LEFT_CAMERA_ID = int(os.environ.get('LEFT_CAMERA_ID', 4))     # Blind spot left
        RIGHT_CAMERA_ID = int(os.environ.get('RIGHT_CAMERA_ID', 6))   # Blind spot right
        DMS_CAMERA_ID = int(os.environ.get('DMS_CAMERA_ID', 8))       # DMS driver-facing
    else:
        TOP_CAMERA_ID = int(os.environ.get('TOP_CAMERA_ID', 0))      # Pothole top view
        BOTTOM_CAMERA_ID = int(os.environ.get('BOTTOM_CAMERA_ID', 1))  # Pothole bottom view
        LEFT_CAMERA_ID = int(os.environ.get('LEFT_CAMERA_ID', 2))     # Blind spot left
        RIGHT_CAMERA_ID = int(os.environ.get('RIGHT_CAMERA_ID', 3))   # Blind spot right
        DMS_CAMERA_ID = int(os.environ.get('DMS_CAMERA_ID', 4))       # DMS driver-facing
    
    @staticmethod
    def resolve_camera_ids():
        """
        Resolve all camera IDs using saved device identity from camera_config.json.
        Call this at app startup. On Jetson, auto-detects correct /dev/videoN indexes.
        On Windows/Linux, returns the fallback indexes.
        """
        defaults = {
            'TOP_CAMERA_ID': Config.TOP_CAMERA_ID,
            'BOTTOM_CAMERA_ID': Config.BOTTOM_CAMERA_ID,
            'LEFT_CAMERA_ID': Config.LEFT_CAMERA_ID,
            'RIGHT_CAMERA_ID': Config.RIGHT_CAMERA_ID,
            'DMS_CAMERA_ID': Config.DMS_CAMERA_ID,
        }
        
        import platform as _platform
        if _platform.system() != 'Linux':
            return defaults
        
        try:
            from app.services.camera_resolver import resolve_camera_id
            return {
                'TOP_CAMERA_ID': resolve_camera_id('pothole_top', Config.TOP_CAMERA_ID),
                'BOTTOM_CAMERA_ID': resolve_camera_id('pothole_bottom', Config.BOTTOM_CAMERA_ID),
                'LEFT_CAMERA_ID': resolve_camera_id('blindspot_left', Config.LEFT_CAMERA_ID),
                'RIGHT_CAMERA_ID': resolve_camera_id('blindspot_right', Config.RIGHT_CAMERA_ID),
                'DMS_CAMERA_ID': resolve_camera_id('dms', Config.DMS_CAMERA_ID),
            }
        except Exception as e:
            print(f"⚠️ Camera resolver failed, using fallback IDs: {e}")
            return defaults
    # MQTT Configuration
    MQTT_BROKER = os.environ.get('MQTT_BROKER', '10.42.0.1')
    MQTT_PORT = int(os.environ.get('MQTT_PORT', 1883))
    MQTT_ENABLED = os.environ.get('MQTT_ENABLED', 'true').lower() == 'true'

