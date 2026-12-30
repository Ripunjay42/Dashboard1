from flask import Blueprint, jsonify, request, current_app
from app.controllers import dms_controller
import traceback

dms_bp = Blueprint('dms', __name__)


@dms_bp.route('/preload', methods=['POST'])
def preload_model():
    """Preload the DMS model (called by frontend on app start)"""
    try:
        from app.services.dms_detector import get_global_detector
        get_global_detector()
        return jsonify({'status': 'success', 'message': 'DMS model preloaded'})
    except Exception as e:
        print(f"\u274c DMS preload error: {e}\n{traceback.format_exc()}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@dms_bp.route('/start', methods=['POST'])
def start_detection():
    """Start DMS detection"""
    try:
        # Use resolved camera ID (auto-detected from device identity on Jetson)
        from app.services.camera_resolver import resolve_camera_id
        camera_id = resolve_camera_id('dms', current_app.config.get('DMS_CAMERA_ID', 8))
        
        result = dms_controller.start_detection(camera_id)
        if isinstance(result, tuple):
            return jsonify(result[0]), result[1]
        return jsonify(result)
    except Exception as e:
        print(f"\u274c DMS start route error: {e}\n{traceback.format_exc()}")
        return jsonify({'status': 'error', 'message': f'Failed to start: {str(e)}'}), 500


@dms_bp.route('/stop', methods=['POST'])
def stop_detection():
    """Stop DMS detection"""
    try:
        result = dms_controller.stop_detection()
        if isinstance(result, tuple):
            return jsonify(result[0]), result[1]
        return jsonify(result)
    except Exception as e:
        print(f"\u274c DMS stop route error: {e}")
        return jsonify({'status': 'success', 'message': 'Stop completed with cleanup'})


@dms_bp.route('/status', methods=['GET'])
def get_status():
    """Get DMS detection status"""
    try:
        result = dms_controller.get_stream_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({'status': 'inactive', 'running': False, 'is_drowsy': False, 'is_yawning': False, 'ear_value': 0.0, 'yawn_value': 0.0})


@dms_bp.route('/video_feed', methods=['GET'])
def video_feed():
    """Video streaming endpoint (MJPEG - legacy)"""
    return dms_controller.video_feed()


# ─── SNAPSHOT ROUTE (polling-based, used by frontend) ───

@dms_bp.route('/frame', methods=['GET'])
def frame():
    """Single JPEG frame from DMS camera (short-lived request)"""
    return dms_controller.snapshot()


@dms_bp.route('/live-status', methods=['GET'])
def live_status():
    """State of the uplink that streams DMS data to the HPC digital twin"""
    from app.services import live_uplink
    return jsonify(live_uplink.status())


@dms_bp.route('/reports', methods=['GET'])
def dt_reports():
    """Analytics reports sent by the HPC digital twin (newest first)"""
    from app.services import live_uplink
    return jsonify({'reports': live_uplink.list_reports()})


@dms_bp.route('/reports/read', methods=['POST'])
def dt_reports_read():
    from app.services import live_uplink
    live_uplink.mark_reports_read()
    return jsonify({'status': 'success'})


# start collecting analytics reports from the HPC as soon as the backend is up (works in every mode)
try:
    from app.services import live_uplink as _lu
    _lu.start_report_listener()
except Exception as _e:
    print(f'report listener not started: {_e}')
