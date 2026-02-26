from flask import Blueprint, jsonify, request, current_app
from app.controllers import blindspot_controller
import traceback

blindspot_bp = Blueprint('blindspot', __name__)


@blindspot_bp.route('/preload', methods=['POST'])
def preload_models():
    """Preload the blind spot detection models (called by frontend on app start)"""
    try:
        from app.services.blindspot_detector import get_global_detector
        get_global_detector()
        return jsonify({'status': 'success', 'message': 'Models preloaded'})
    except Exception as e:
        print(f"\u274c Blindspot preload error: {e}\n{traceback.format_exc()}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@blindspot_bp.route('/start', methods=['POST'])
def start_detection():
    """Start blind spot detection with optional single camera mode"""
    try:
        # Use resolved camera IDs (auto-detected from device identity on Jetson)
        from app.services.camera_resolver import resolve_camera_id
        left_cam_id = resolve_camera_id('blindspot_left', current_app.config.get('LEFT_CAMERA_ID', 4))
        right_cam_id = resolve_camera_id('blindspot_right', current_app.config.get('RIGHT_CAMERA_ID', 6))
        
        # Get camera mode from request body (default: 'left' for less Jetson load)
        data = request.get_json() or {}
        camera_mode = data.get('camera', 'left')  # 'left', 'right', or 'both'
        
        result = blindspot_controller.start_detection(left_cam_id, right_cam_id, camera_mode)
        if isinstance(result, tuple):
            return jsonify(result[0]), result[1]
        return jsonify(result)
    except Exception as e:
        print(f"\u274c Blindspot start route error: {e}\n{traceback.format_exc()}")
        return jsonify({'status': 'error', 'message': f'Failed to start: {str(e)}'}), 500


@blindspot_bp.route('/stop', methods=['POST'])
def stop_detection():
    """Stop blind spot detection"""
    try:
        result = blindspot_controller.stop_detection()
        if isinstance(result, tuple):
            return jsonify(result[0]), result[1]
        return jsonify(result)
    except Exception as e:
        print(f"\u274c Blindspot stop route error: {e}")
        return jsonify({'status': 'success', 'message': 'Stop completed with cleanup'})


@blindspot_bp.route('/status', methods=['GET'])
def get_status():
    """Get detection status"""
    try:
        result = blindspot_controller.get_stream_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({'status': 'inactive', 'running': False, 'left_danger': False, 'right_danger': False})


@blindspot_bp.route('/left_feed', methods=['GET'])
def left_video_feed():
    """Left camera video streaming endpoint (MJPEG - legacy)"""
    return blindspot_controller.left_video_feed()


@blindspot_bp.route('/right_feed', methods=['GET'])
def right_video_feed():
    """Right camera video streaming endpoint (MJPEG - legacy)"""
    return blindspot_controller.right_video_feed()


# ─── SNAPSHOT ROUTES (polling-based, used by frontend) ───

@blindspot_bp.route('/left_frame', methods=['GET'])
def left_frame():
    """Single JPEG frame from left camera (short-lived request)"""
    return blindspot_controller.left_snapshot()


@blindspot_bp.route('/right_frame', methods=['GET'])
def right_frame():
    """Single JPEG frame from right camera (short-lived request)"""
    return blindspot_controller.right_snapshot()
