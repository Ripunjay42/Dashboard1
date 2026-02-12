from flask import Flask
from flask_cors import CORS
from app.config import Config
import os

# Global flag to prevent re-initialization on Flask reloader
_initialized = False

def create_app():
    global _initialized
    
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Enable CORS
    CORS(app)
    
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
    
    # Resolve persistent camera IDs on startup (auto-detects correct indexes)
    # Works on both Jetson and Intel NUC (any Linux with camera_config.json)
    import platform as _platform
    if _platform.system() == 'Linux':
        try:
            resolved = Config.resolve_camera_ids()
            for key, value in resolved.items():
                app.config[key] = value
        except Exception as e:
            print(f"⚠️ Camera auto-resolve failed: {e}")
    
    return app
