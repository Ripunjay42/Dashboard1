from flask import Flask, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO
from app.config import Config
import os
import traceback

# Global SocketIO instance — importable by services for real-time frame/status push
socketio = SocketIO()

# Global flag to prevent re-initialization on Flask reloader
_initialized = False

def create_app():
    global _initialized
    
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Enable CORS
    CORS(app)
    
    # ─── Global Error Handlers ───
    # CRITICAL: Catch ALL unhandled exceptions and return proper JSON responses.
    # Without this, Flask-SocketIO's threading WSGI middleware can fail to return
    # a valid WSGI response, causing werkzeug "write() before start_response" errors.
    @app.errorhandler(Exception)
    def handle_exception(e):
        """Catch-all error handler — ensures a valid HTTP response is ALWAYS returned."""
        tb = traceback.format_exc()
        print(f"❌ Unhandled exception: {e}\n{tb}")
        return jsonify({
            'status': 'error',
            'message': f'Internal server error: {str(e)}'
        }), 500

    @app.errorhandler(500)
    def handle_500(e):
        """Handle 500 errors explicitly with JSON response."""
        print(f"❌ 500 error: {e}")
        return jsonify({
            'status': 'error',
            'message': 'Internal server error'
        }), 500

    @app.errorhandler(404)
    def handle_404(e):
        return jsonify({'status': 'error', 'message': 'Not found'}), 404
    
    # ─── Initialize Flask-SocketIO ───
    # async_mode='threading' for compatibility with existing threading.Thread workers.
    # Supports emitting from background threads (video/AI threads) without issues.
    socketio.init_app(
        app,
        cors_allowed_origins="*",
        async_mode='threading',
        ping_timeout=10,
        ping_interval=5,
        max_http_buffer_size=1 * 1024 * 1024,  # 1 MB max for binary frames
    )
    
    # ─── SocketIO client tracking (for efficient emit skipping) ───
    from app.services.camera_manager import ws_client_connected, ws_client_disconnected
    
    @socketio.on('connect')
    def handle_connect():
        ws_client_connected()
        print('🔌 WebSocket client connected')
    
    @socketio.on('disconnect')
    def handle_disconnect():
        ws_client_disconnected()
        print('🔌 WebSocket client disconnected')
    
    # Register blueprints
    from app.routes.hello_routes import hello_bp
    from app.routes.pothole_routes import pothole_bp
    from app.routes.blindspot_routes import blindspot_bp
    from app.routes.mqtt_routes import mqtt_bp
    from app.routes.dms_routes import dms_bp
    from app.routes.cleanup_routes import cleanup_bp
    
    app.register_blueprint(hello_bp)
    app.register_blueprint(pothole_bp, url_prefix='/api/pothole')
    app.register_blueprint(blindspot_bp, url_prefix='/api/blindspot')
    app.register_blueprint(mqtt_bp, url_prefix='/api/mqtt')
    app.register_blueprint(dms_bp, url_prefix='/api/dms')
    app.register_blueprint(cleanup_bp, url_prefix='/api/cleanup')
    
    # Models will be loaded lazily on first use (when user clicks feature)
    # No pre-initialization - cameras start only when user clicks Pothole/Blind Spot
    
    # Resolve persistent camera IDs on startup (auto-detects correct indexes on Jetson)
    if Config.IS_JETSON:
        try:
            resolved = Config.resolve_camera_ids()
            for key, value in resolved.items():
                app.config[key] = value
        except Exception as e:
            print(f"⚠️ Camera auto-resolve failed: {e}")
    
    return app
