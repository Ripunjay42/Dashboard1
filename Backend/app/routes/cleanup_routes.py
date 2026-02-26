from flask import Blueprint, jsonify
import gc

cleanup_bp = Blueprint('cleanup', __name__)


@cleanup_bp.route('/force', methods=['POST'])
def force_cleanup():
    """
    Force garbage collection and camera cleanup.
    Called when user clicks home button or browser refresh to free resources.
    """
    print("🧹 Force cleanup requested - stopping all services...")
    
    try:
        # Import camera manager for emergency cleanup
        from app.services.camera_manager import cleanup_all_cameras, nuke_all_services
        
        # ⚡ Nuke all services via registry (fastest path)
        nuke_all_services()
        
        # Import controllers directly to clear their globals
        from app.controllers import pothole_controller
        from app.controllers import blindspot_controller
        from app.controllers import dms_controller
        
        # Stop pothole detection
        try:
            pothole_controller.stop_detection()
            print("  ✓ Pothole stopped")
        except Exception as e:
            print(f"  ✗ Pothole cleanup error: {e}")
        
        # Stop blindspot detection
        try:
            blindspot_controller.stop_detection()
            print("  ✓ Blindspot stopped")
        except Exception as e:
            print(f"  ✗ Blindspot cleanup error: {e}")
        
        # Stop DMS detection
        try:
            dms_controller.stop_detection()
            print("  ✓ DMS stopped")
        except Exception as e:
            print(f"  ✗ DMS cleanup error: {e}")
        
        # NOTE: MQTT service is NOT stopped during cleanup
        # It should keep running for dashboard controls
        
        # Shutdown the persistent camera pool (releases all cameras)
        try:
            from app.services.camera_pool import shutdown as pool_shutdown
            pool_shutdown()
            print("  ✓ Camera pool shut down")
        except Exception as e:
            print(f"  ✗ Camera pool shutdown error: {e}")
        
        # Emergency camera cleanup (legacy)
        cleanup_all_cameras()
        print("  ✓ Camera manager cleaned")
        
        # Force garbage collection (3 passes for thorough cleanup)
        collected = []
        for i in range(3):
            collected.append(gc.collect())
        
        # Try to clear CUDA cache if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                print("  ✓ CUDA cache cleared")
        except:
            pass
        
        print(f"✓ Force cleanup complete - {sum(collected)} objects collected")
        
        return jsonify({
            'status': 'success',
            'message': 'All cameras stopped and garbage collected',
            'garbage_collected': sum(collected)
        })
    
    except Exception as e:
        print(f"✗ Force cleanup error: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500
