import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import threading
import time
import platform
import os
import gc
import warnings
from queue import Queue

# Suppress JPEG corruption warnings (common with USB cameras on Jetson)
warnings.filterwarnings('ignore', message='Corrupt JPEG data')

# Jetson Orin Nano: Prevent segmentation faults
os.environ['OPENCV_VIDEOIO_PRIORITY_GSTREAMER'] = '1'
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
# Disable problematic CUDA optimizations on Jetson
if 'jetson' in platform.processor().lower() or os.path.exists('/etc/nv_tegra_release'):
    os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False  # Disable for stability on Jetson
    torch.backends.cudnn.deterministic = True
else:
    # Enable CUDA optimizations for other platforms
    torch.backends.cudnn.benchmark = True

# Global model instance for reuse
_global_detector = None
_detector_lock = threading.Lock()


# ===============================================
# MODEL ARCHITECTURE  —  V11
# ===============================================

class DecoderBlock(torch.nn.Module):
    """
    Decoder block used by the V11 pothole model.
    Upsampling happens outside the block so the block only
    performs two Conv-BN-ReLU stages on the concatenated tensor.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, out_ch, 3, padding=1),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(out_ch, out_ch, 3, padding=1),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetResNet50V11(torch.nn.Module):
    """ResNet-50 encoder U-Net with skip connections for the V11 checkpoint."""

    def __init__(self):
        super().__init__()

        resnet = torch.hub.load(
            "pytorch/vision:v0.10.0", "resnet50", pretrained=False
        )

        self.enc0 = torch.nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.enc1 = torch.nn.Sequential(resnet.maxpool, resnet.layer1)
        self.enc2 = resnet.layer2
        self.enc3 = resnet.layer3
        self.enc4 = resnet.layer4

        self.center = torch.nn.Sequential(
            torch.nn.Conv2d(2048, 512, 3, padding=1),
            torch.nn.BatchNorm2d(512),
            torch.nn.ReLU(inplace=True),
        )

        self.dec4 = DecoderBlock(512 + 1024, 256)
        self.dec3 = DecoderBlock(256 + 512, 128)
        self.dec2 = DecoderBlock(128 + 256, 64)
        self.dec1 = DecoderBlock(64 + 64, 32)
        self.dec0 = DecoderBlock(32, 16)

        self.seg_head = torch.nn.Sequential(
            torch.nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        c = self.center(s4)

        d4 = self.dec4(torch.cat([
            torch.nn.functional.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False),
            s3], dim=1))

        d3 = self.dec3(torch.cat([
            torch.nn.functional.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=False),
            s2], dim=1))

        d2 = self.dec2(torch.cat([
            torch.nn.functional.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False),
            s1], dim=1))

        d1 = self.dec1(torch.cat([
            torch.nn.functional.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False),
            s0], dim=1))

        d0 = self.dec0(
            torch.nn.functional.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        )

        return self.seg_head(d0)


# Backward-compatible alias for any local imports that still use the old name.
UNetResNet50 = UNetResNet50V11


class PotholeDetector:
    
    def __init__(self, model_path, device=None):
        print(f"Loading model (JETSON ORIN OPTIMIZED)...")
        start_time = time.time()
        
        # Detect Jetson device
        self.is_jetson = self._detect_jetson()
        
        # Set device with proper error handling and memory checks
        if device:
            self.device = device
        elif torch.cuda.is_available() and self.is_jetson:
            # Check if CUDA has enough memory before attempting to use it
            try:
                # Clear any cached memory first
                torch.cuda.empty_cache()
                
                # Try to allocate a small test tensor to verify CUDA works
                test_tensor = torch.zeros((1, 3, 64, 64), device='cuda')
                del test_tensor
                torch.cuda.empty_cache()
                
                self.device = 'cuda'
                print("✓ CUDA available on Jetson Orin Nano")
                
                # Set memory fraction to prevent OOM (use max 80% of GPU memory)
                torch.cuda.set_per_process_memory_fraction(0.8, 0)
            except Exception as e:
                print(f" CUDA memory allocation failed: {e}")
                print("   Falling back to CPU mode")
                self.device = 'cpu'
        elif torch.cuda.is_available():
            self.device = 'cuda'
            print(" CUDA available")
        else:
            self.device = 'cpu'
            print(" Using CPU mode")
        
        # Input size MUST match training (512x512 for UNetResNet50)
        # Jetson-specific optimizations for inference resolution
        if self.is_jetson:
            if self.device == 'cuda':
                # CUDA MODE: Use smaller input for Jetson to avoid OOM
                self.input_size = (256, 256)  # Reduced for Jetson GPU memory
                self.threshold = 0.5
                print(f"   Jetson Orin detected - CUDA MODE: {self.input_size}")
            else:
                # CPU MODE: Even smaller for speed
                self.input_size = (128, 128)
                self.threshold = 0.5
                print(f"   Jetson Orin detected - CPU MODE: {self.input_size}")
        else:
            # Full resolution for powerful machines
            self.input_size = (512, 512)
            self.threshold = 0.5
            print(f"   Using full resolution: {self.input_size}")
        
        try:
            self.use_tensorrt = False  # TensorRT not used for this model
            
            print(f"   Building UNetResNet50V11 model...")
            
            # Aggressive garbage collection before building model
            gc.collect()
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            
            # Build model (same architecture as training)
            try:
                self.model = UNetResNet50V11()
                print(f"   Model architecture created")
            except Exception as e:
                print(f" Failed to create model: {e}")
                raise
            
            # Load trained weights with error handling
            if os.path.exists(model_path):
                print(f"   Loading weights: {model_path}")
                
                # Load weights to CPU first to avoid CUDA allocation errors
                try:
                    state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
                    self.model.load_state_dict(state_dict, strict=False)
                    print(f"   Weights loaded to CPU")
                    
                    # Clean up state_dict from memory
                    del state_dict
                    gc.collect()
                except Exception as e:
                    print(f" Failed to load weights: {e}")
                    raise
            else:
                print(f"Warning: Model file not found at {model_path}")
            
            # Move to device AFTER loading weights with proper error handling
            try:
                if self.device == 'cuda':
                    print(f"   Moving model to CUDA...")
                    
                    # Aggressive memory cleanup before CUDA transfer
                    gc.collect()
                    torch.cuda.empty_cache()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()  # Wait for all operations to complete
                    
                    # Try to move model to CUDA
                    self.model = self.model.to(self.device)
                    print(f"    Model successfully moved to CUDA")
                    
                    # Clear cache again after model transfer
                    torch.cuda.empty_cache()
                else:
                    self.model = self.model.to(self.device)
                    
            except RuntimeError as e:
                print(f" CUDA out of memory: {e}")
                print("   Falling back to CPU mode")
                
                # Force cleanup
                if hasattr(self, 'model'):
                    del self.model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Rebuild model on CPU
                self.device = 'cpu'
                self.model = UNetResNet50()
                state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
                self.model.load_state_dict(state_dict, strict=False)
                del state_dict
                self.model = self.model.to('cpu')
                
                # Update input size for CPU mode
                if self.is_jetson:
                    self.input_size = (128, 128)
                    print(f"   Using CPU-optimized input size: {self.input_size}")
            
            self.model.eval()
            
            # Disable gradient computation globally for this model
            for param in self.model.parameters():
                param.requires_grad = False
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

        # Preprocessing pipeline - OPTIMIZED
        self.transform = transforms.Compose([
            transforms.Resize(self.input_size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
        # Warm-up inference (prevents first-frame crash on Jetson)
        if self.is_jetson and self.device == 'cuda':
            try:
                print(" Warming up CUDA model...")
                
                # Small dummy frame for warm-up (reduces memory usage)
                dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
                
                # Clear cache before warm-up
                torch.cuda.empty_cache()
                
                # Run warm-up inference
                _ = self.detect(dummy_frame)
                
                # Aggressive cleanup after warm-up
                gc.collect()
                torch.cuda.empty_cache()
                
                print(" CUDA model warmed up successfully")
            except Exception as e:
                print(f" Warm-up failed: {e}")
                print("   This is normal, model will work during actual inference")
        elif self.is_jetson:
            print(" Skipping warm-up (CPU mode)")
        
        load_time = time.time() - start_time
        print(f" Model loaded in {load_time:.2f}s on {self.device}")
    
    def _detect_jetson(self):
        """Detect if running on Jetson device"""
        try:
            # Check for Jetson Orin/Nano/Xavier
            if os.path.exists('/etc/nv_tegra_release'):
                return True
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read().lower()
                return 'jetson' in model or 'tegra' in model
        except:
            return False

    def preprocess(self, frame):
        """Optimized preprocessing"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        return tensor

    def postprocess(self, output, original_size):
        """Optimized postprocessing with better mask generation"""
        prob_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        mask = (prob_mask > self.threshold).astype(np.uint8)
        mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), 
                                  interpolation=cv2.INTER_NEAREST)
        return mask_resized * 255

    def detect(self, frame):
        """Run inference on a single frame with CUDA acceleration - FAST VERSION"""
        try:
            original_size = frame.shape[:2]
            
            # ---- FAST PREPROCESSING (no PIL, direct numpy/torch) ----
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, self.input_size)
            
            tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
            tensor = transforms.functional.normalize(
                tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            tensor = tensor.unsqueeze(0).to(self.device, non_blocking=True)
            
            # ---- INFERENCE ----
            with torch.no_grad():
                if self.device == 'cuda':
                    # Use mixed precision for faster inference
                    with torch.cuda.amp.autocast():
                        output = self.model(tensor)
                else:
                    output = self.model(tensor)
            
            # ---- POSTPROCESS ----
            prob_mask = torch.sigmoid(output)[0, 0].cpu().numpy()
            mask = (prob_mask > self.threshold).astype(np.uint8)
            
            mask_resized = cv2.resize(mask, (original_size[1], original_size[0]),
                                      interpolation=cv2.INTER_NEAREST)
            
            # Cleanup for Jetson
            if self.is_jetson:
                del tensor, output
                if self.device == 'cuda':
                    torch.cuda.empty_cache()
            
            return mask_resized * 255
            
        except Exception as e:
            print(f" Detection error: {e}")
            return np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)


def get_global_detector(model_path):
    """Get or create the global detector instance (singleton pattern)"""
    global _global_detector
    with _detector_lock:
        if _global_detector is None:
            _global_detector = PotholeDetector(model_path)
    return _global_detector


def unload_global_detector():
    """Unload the global detector instance to free memory"""
    global _global_detector
    with _detector_lock:
        if _global_detector is not None:
            print("Unloading pothole detection model from memory...")
            # Clear model from memory
            del _global_detector
            _global_detector = None
            # Force garbage collection
            gc.collect()
            # Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(" Pothole model unloaded")


def get_camera_pipeline(camera_id=0):
    """
    Get optimized camera pipeline based on platform
    Returns: [(pipeline, backend), ...]
    """
    system = platform.system()
    
    # Detect if running on Jetson device
    is_jetson = False
    is_jetson_orin = False
    try:
        if os.path.exists('/etc/nv_tegra_release'):
            is_jetson = True
            with open('/etc/nv_tegra_release', 'r') as f:
                content = f.read()
                if 'orin' in content.lower():
                    is_jetson_orin = True
    except:
        pass
    
    if is_jetson:
        if is_jetson_orin:
            print(" Jetson Orin Nano detected - Using GStreamer + V4L2 pipelines")
        else:
            print(" Jetson Nano detected - Using GStreamer + V4L2 pipelines")
        
        # OPTIMIZED: GStreamer MJPEG first (hardware decode, zero-copy, lowest latency),
        # then V4L2 fallback (proven on Orin Nano USB cameras).
        from app.services.camera_manager import get_jetson_camera_pipelines
        return get_jetson_camera_pipelines(camera_id, width=640, height=480, fps=30)
    
    elif system == "Linux":
        print(" Linux detected - Using V4L2 GStreamer")
        # Optimized GStreamer pipeline for Jetson with higher FPS
        gst = (
            f"v4l2src device=/dev/video{camera_id} io-mode=2 ! "
            "video/x-raw, width=640, height=480, framerate=60/1 ! "
            "videoscale ! video/x-raw, width=480, height=360 ! "
            "videoconvert ! "
            "video/x-raw, format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false"
        )
        return [(gst, cv2.CAP_GSTREAMER), (camera_id, cv2.CAP_V4L2)]
    
    else:
        print(" Windows detected - Using DirectShow")
        # Windows - use DirectShow (default) with optimizations
        return [(camera_id, cv2.CAP_DSHOW), (camera_id, cv2.CAP_ANY)]


class VideoStreamManager:
    """
    HIGH PERFORMANCE ARCHITECTURE: Two Parallel Threads
    
    Thread 1 (Video): Camera → Encode → Stream (FAST, no AI) + SocketIO push
    Thread 2 (AI): Copy frame → Detect → Update status (SLOW, independent)
    
    OPTIMIZATIONS:
      - ThreadedCamera: dedicated grab thread → always-latest frame, zero stale reads
      - SocketIO: push frames + status to frontend (eliminates HTTP polling overhead)
    
    Result: Smooth 30 FPS video + accurate detection, NO LAG!
    """
    
    def __init__(self, model_path, camera_id=0):
        # Use global detector instance
        self.detector = get_global_detector(model_path)
        self.camera_id = camera_id
        self.cap = None
        self.threaded_cam = None  # ThreadedCamera wrapper
        self.is_running = False
        self.lock = threading.Lock()
        self._stop_event = threading.Event()  # More reliable stop signal
        
        # Thread references for proper cleanup
        self._video_thread = None
        self._ai_thread = None
        
        # Shared buffers (thread-safe)
        self.latest_frame = None  # Raw frame from camera (for AI thread)
        self.encoded_frame = None  # JPEG frame (for streaming)
        self.pothole_detected = False  # Detection result (from AI thread)
        self.current_mask = None  # Detection mask (from AI thread)
        
        # Detection smoothing (INSTANT MODE - NO DELAY)
        self.detection_history = []
        self.detection_history_size = 3  # Absolute minimum: 3 frames @ 30fps = ~100ms
        self.min_detections_to_start = 2  # 2/3 = 67% to START (instant trigger)
        self.min_detections_to_continue = 1  # 1/3 = 33% to CONTINUE (ultra responsive)
        self.is_currently_detecting = False
        self.frames_since_detection = 0
        self.detection_persistence = 5  # Instant clear (5 frames = ~167ms)
        
        # Performance settings (Adaptive for CUDA/CPU)
        # OPTIMIZED FOR JETSON: Balance quality and speed
        if hasattr(self.detector, 'is_jetson') and self.detector.is_jetson:
            if self.detector.device == 'cuda':
                self.jpeg_quality = 50  # Lower for faster encoding on Jetson
            else:
                self.jpeg_quality = 45  # CPU: Even lower for speed
        else:
            self.jpeg_quality = 70  # Higher for powerful machines
    
    def _open_camera(self):
        """Open camera with platform-specific optimizations and ThreadedCamera wrapper"""
        if self.threaded_cam is not None and self.threaded_cam.isOpened():
            return True
        
        print(f"📹 Opening camera {self.camera_id}...")
        start_time = time.time()
        
        # Try multiple pipelines based on platform
        pipelines = get_camera_pipeline(self.camera_id)
        
        for idx, (pipeline, backend) in enumerate(pipelines):
            try:
                print(f"   Attempt {idx+1}/{len(pipelines)}: {pipeline if isinstance(pipeline, str) else f'Camera {pipeline}'}")
                
                # Reduced delay for faster camera opening on Jetson
                if idx > 0:
                    time.sleep(0.1)  # Reduced from 0.3s for faster opening
                
                # Handle None backend (direct index)
                if backend is None:
                    self.cap = cv2.VideoCapture(pipeline)
                else:
                    self.cap = cv2.VideoCapture(pipeline, backend)
                
                if not self.cap.isOpened():
                    print(f"     Failed to open")
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    continue
                
                # Set properties BEFORE testing read (important for Jetson stability)
                if backend not in [cv2.CAP_GSTREAMER, None]:
                    try:
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # No buffering for low latency
                        # Increase FPS to 60 for Jetson if supported
                        if hasattr(self.detector, 'is_jetson') and self.detector.is_jetson:
                            self.cap.set(cv2.CAP_PROP_FPS, 60)
                        else:
                            self.cap.set(cv2.CAP_PROP_FPS, 30)
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # MJPEG for fast capture
                    except:
                        pass  # Some properties may not be supported
                    # Reduced stabilization delay for faster opening
                    time.sleep(0.1)  # Reduced from 0.3s
                
                # Test read with fewer retries for faster opening
                success = False
                max_attempts = 3 if (hasattr(self.detector, 'is_jetson') and self.detector.is_jetson) else 5
                for attempt in range(max_attempts):
                    ret, frame = self.cap.read()
                    if ret and frame is not None and frame.size > 0:
                        success = True
                        print(f"    Success on attempt {attempt + 1}")
                        break
                    time.sleep(0.05)  # Reduced from 0.2s
                
                if success:
                    open_time = time.time() - start_time
                    # Wrap in ThreadedCamera for always-latest frame reads
                    from app.services.camera_manager import ThreadedCamera
                    self.threaded_cam = ThreadedCamera(self.cap)
                    print(f" Camera opened in {open_time:.2f}s (ThreadedCamera active)\n")
                    return True
                else:
                    print(f"    Could not read frames")
                    self.cap.release()
                    
            except Exception as e:
                print(f"    Failed: {e}")
                if self.cap:
                    self.cap.release()
                continue
        
        print("Failed to open camera with any method")
        print("    Tip: Close other apps using the camera (Zoom, Teams, etc.)")
        self.cap = None
        return False
    
    def start(self):
        """Start both parallel threads: Video + AI"""
        if self.is_running:
            return True
        
        # Import camera manager for lock management
        from app.services.camera_manager import acquire_camera_lock, release_camera_lock, force_release_camera
        
        # Acquire camera lock before opening
        if not acquire_camera_lock("pothole", timeout=5.0):
            print(" Could not acquire camera lock - another service may be using the camera")
            return False
        
        # Open camera if not already open
        if self.threaded_cam is None or not self.threaded_cam.isOpened():
            if not self._open_camera():
                release_camera_lock("pothole")  # Release lock if camera open fails
                return False
        else:
            print("Camera already initialized, starting threads...")
        
        # ⚡ GUARD: Check if we were nuked during camera open (fast-switch race).
        # If _stop_event was set by force_nuke_manager(), bail out instead of
        # overriding the nuke with is_running=True / _stop_event.clear().
        if self._stop_event.is_set():
            print(" Pothole: Aborted - nuked during camera open (fast-switch)")
            if self.threaded_cam:
                force_release_camera(self.threaded_cam, "pothole-aborted")
                self.threaded_cam = None
            if self.cap:
                force_release_camera(self.cap, "pothole-aborted")
                self.cap = None
            release_camera_lock("pothole")
            return False
        
        self.is_running = True
        self._stop_event.clear()  # Clear stop event before starting threads
        
        # Thread 1: FAST video streaming (no AI)
        self._video_thread = threading.Thread(target=self._video_stream_loop, daemon=True)
        self._video_thread.start()
        
        # Thread 2: SLOW AI inference (independent)
        self._ai_thread = threading.Thread(target=self._ai_inference_loop, daemon=True)
        self._ai_thread.start()
        
        print(" Two parallel threads started:")
        print("  - Thread 1: Video streaming (30 FPS)")
        print("  - Thread 2: AI inference (REAL-TIME, adaptive)")
        
        return True
    
    def _video_stream_loop(self):
        """
        THREAD 1: FAST Video Streaming - SMOOTH LAG-FREE FOR JETSON
        Uses ThreadedCamera for always-latest frames.
        Pushes frames via SocketIO (no HTTP polling overhead).
        """
        frame_counter = 0
        last_gc = time.time()
        last_frame_id = 0
        last_ws_emit = 0
        ws_emit_interval = 0.040 if (hasattr(self.detector, 'is_jetson') and self.detector.is_jetson) else 0.030  # 25fps Jetson, 33fps desktop
        
        while self.is_running and not self._stop_event.is_set():
            tcam = self.threaded_cam
            if tcam is None or not tcam.isOpened():
                break
            
            # Quick check for stop signal
            if self._stop_event.is_set():
                break
            
            # More frequent garbage collection to prevent memory buildup (every 20 seconds)
            current_time = time.time()
            if current_time - last_gc > 20.0:  # Less frequent to avoid FPS stutters
                gc.collect()
                if hasattr(self.detector, 'device') and self.detector.device == 'cuda':
                    torch.cuda.empty_cache()
                last_gc = current_time
                print(f"🗑️ Pothole: GC performed (frame {frame_counter})")
            
            # Read latest frame from ThreadedCamera (non-blocking, always fresh)
            current_frame_id = tcam.frame_id
            if current_frame_id == last_frame_id:
                # No new frame yet — brief sleep to avoid CPU spin
                if self._stop_event.wait(timeout=0.002):
                    break
                continue
            last_frame_id = current_frame_id
            
            ret, frame = tcam.read()
            if not ret or frame is None:
                if self._stop_event.wait(timeout=0.001):
                    break
                continue
            
            # Need a copy since ThreadedCamera may overwrite the buffer
            frame = frame.copy()
            frame_counter += 1
            
            # Save raw frame for AI thread + get latest mask
            with self.lock:
                self.latest_frame = frame  # AI thread will copy if needed
                current_mask = self.current_mask
            
            # Quick check for stop signal before heavy operations
            if self._stop_event.is_set():
                break
            
            # Apply overlay immediately if we have detection
            if current_mask is not None:
                color_mask = np.zeros_like(frame)
                color_mask[current_mask > 0] = [0, 0, 255]  # Red
                overlay_frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
            else:
                overlay_frame = frame
            
            # Smart resize for Jetson - INTER_NEAREST is fastest (4x faster than INTER_LINEAR)
            if hasattr(self.detector, 'is_jetson') and self.detector.is_jetson:
                overlay_frame = cv2.resize(overlay_frame, (480, 360), interpolation=cv2.INTER_NEAREST)
            
            # Ultra-fast JPEG encoding - quality over optimization for max FPS
            encode_param = [
                int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality
            ]
            ret, buffer = cv2.imencode('.jpg', overlay_frame, encode_param)
            
            # Clean up overlay_frame immediately
            del overlay_frame
            
            if ret:
                frame_bytes = buffer.tobytes()
                
                with self.lock:
                    # Delete old encoded frame before replacing
                    old_frame = self.encoded_frame
                    self.encoded_frame = frame_bytes
                
                # Delete outside lock to minimize lock time
                if old_frame is not None:
                    del old_frame
                del buffer
                
                # Push frame via SocketIO (rate-limited)
                now = time.time()
                if now - last_ws_emit >= ws_emit_interval:
                    from app.services.camera_manager import emit_ws_event
                    emit_ws_event('pothole_top_frame', frame_bytes)
                    last_ws_emit = now
            
            # Micro-sleep to prevent CPU thrashing (improves overall smoothness)
            time.sleep(0.001)
        
        print(" Pothole video thread exiting")
    
    def _ai_inference_loop(self):
        """
        THREAD 2: AI Inference - JETSON OPTIMIZED
        Frame skipping and adaptive resolution for smooth performance
        """
        frame_counter = 0
        is_jetson = hasattr(self.detector, 'is_jetson') and self.detector.is_jetson
        skip_count = 4 if is_jetson else 2  # Jetson: every 4th, PC: every 2nd
        
        while self.is_running and not self._stop_event.is_set():
            # Quick exit check at start of each iteration
            if self._stop_event.is_set():
                break
            
            # Frame skipping for Jetson optimization
            frame_counter += 1
            if frame_counter % skip_count != 0:
                if self._stop_event.wait(timeout=0.01):
                    break
                continue
                
            # Get latest frame copy (non-blocking)
            frame_small = None
            original_h, original_w = 0, 0
            
            with self.lock:
                if self.latest_frame is None:
                    pass  # Will sleep below
                else:
                    # Copy and resize frame (video thread now uses direct reference)
                    original_h, original_w = self.latest_frame.shape[:2]
                    
                    # Jetson-optimized: Smaller frames for faster inference
                    if is_jetson:
                        ai_size = (256, 192) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (128, 96)
                    else:
                        ai_size = (320, 240) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (160, 120)
                    
                    frame_small = cv2.resize(self.latest_frame.copy(), ai_size, interpolation=cv2.INTER_LINEAR)
            
            if frame_small is None:
                if self._stop_event.wait(timeout=0.005):
                    break
                continue
            
            # Quick exit check before heavy AI operation
            if self._stop_event.is_set():
                del frame_small
                break
            
            # Run AI inference immediately (GPU accelerated if CUDA available!)
            mask = self.detector.detect(frame_small)
            
            # Resize mask back to original size for overlay (using stored dimensions)
            mask_full = cv2.resize(mask, (original_w, original_h), 
                                  interpolation=cv2.INTER_NEAREST)
            
            # Check if pothole detected
            pothole_pixels = np.sum(mask_full > 0)
            total_pixels = mask_full.shape[0] * mask_full.shape[1]
            is_detected = (pothole_pixels / total_pixels) > 0.005
            
            # Smoothing with history
            self.detection_history.append(is_detected)
            if len(self.detection_history) > self.detection_history_size:
                self.detection_history.pop(0)
            
            detections_count = sum(self.detection_history)
            
            # Hysteresis logic for stable detection
            if not self.is_currently_detecting:
                if detections_count >= self.min_detections_to_start:
                    self.is_currently_detecting = True
                    self.frames_since_detection = 0
                    with self.lock:
                        self.current_mask = mask_full
                        self.pothole_detected = True
                    # Push status via SocketIO (instant, no polling needed)
                    from app.services.camera_manager import emit_ws_event
                    emit_ws_event('pothole_status', {
                        'running': True, 'pothole_detected': True,
                        'top_detected': True, 'bottom_detected': False
                    })
            else:
                if detections_count >= self.min_detections_to_continue:
                    self.frames_since_detection = 0
                    with self.lock:
                        self.current_mask = mask_full
                        self.pothole_detected = True
                else:
                    self.frames_since_detection += 1
                    if self.frames_since_detection > self.detection_persistence:
                        self.is_currently_detecting = False
                        with self.lock:
                            self.current_mask = None
                            self.pothole_detected = False
                        # Push cleared status via SocketIO
                        from app.services.camera_manager import emit_ws_event
                        emit_ws_event('pothole_status', {
                            'running': True, 'pothole_detected': False,
                            'top_detected': False, 'bottom_detected': False
                        })
            
            # Frame skipping is now handled at the start of the loop
        
        print(" Pothole AI thread exiting")
    
    def get_encoded_frame(self):
        """Get pre-encoded JPEG frame for MJPEG streaming"""
        with self.lock:
            if self.encoded_frame is None:
                return None
            return self.encoded_frame
    
    def is_pothole_detected(self):
        """Check if pothole is currently detected"""
        with self.lock:
            return self.pothole_detected
    
    def stop(self):
        """Stop both video and AI threads - ROBUST cleanup for Jetson"""
        print(" Stopping pothole detection...")
        
        # Signal threads to stop using both mechanisms for reliability
        self.is_running = False
        self._stop_event.set()  # Signal threads via event (faster response)
        
        # Import camera manager for proper cleanup
        from app.services.camera_manager import force_release_camera, release_camera_lock
        
        try:
            is_jetson = hasattr(self.detector, 'is_jetson') and self.detector.is_jetson
            
            threads = [
                ('video', self._video_thread),
                ('ai', self._ai_thread)
            ]
            
            # Quick wait with shared 0.5s deadline (not per-thread)
            deadline = time.time() + 0.5
            for name, thread in threads:
                if thread is not None and thread.is_alive():
                    remaining = max(0.05, deadline - time.time())
                    thread.join(timeout=remaining)
            
            # Release camera to unblock stuck threads
            if self.threaded_cam is not None:
                force_release_camera(self.threaded_cam, "pothole")
                self.threaded_cam = None
                self.cap = None
            elif self.cap is not None:
                force_release_camera(self.cap, "pothole")
                self.cap = None
            
            # Brief final join for threads that were stuck on cap.grab()
            for name, thread in threads:
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.15)
                    if thread.is_alive():
                        print(f"Pothole {name} thread abandoned (daemon thread)")
            
            # Clear thread references
            self._video_thread = None
            self._ai_thread = None
        
        except Exception as e:
            print(f" Error during pothole stop cleanup: {e}")
        
        finally:
            # ALWAYS release camera lock, even if cleanup failed
            release_camera_lock("pothole")
        
        # Clear all buffers
        try:
            with self.lock:
                self.latest_frame = None
                self.encoded_frame = None
                self.current_mask = None
                self.pothole_detected = False
        except Exception:
            pass
        
        # Clear detection history
        self.detection_history = []
        self.is_currently_detecting = False
        self.frames_since_detection = 0
        
        # Force garbage collection on Jetson
        gc.collect()
        if hasattr(self.detector, 'device') and self.detector.device == 'cuda':
            torch.cuda.empty_cache()
        
        # Small delay for camera driver on Jetson
        is_jetson = hasattr(self.detector, 'is_jetson') and self.detector.is_jetson
        if is_jetson:
            time.sleep(0.1)
        
        print(" Pothole detection stopped")
        
        print(" Pothole detection stopped")
    
    def is_active(self):
        """Check if stream is active"""
        if self.threaded_cam is not None:
            return self.is_running and self.threaded_cam.isOpened()
        return self.is_running and self.cap is not None and self.cap.isOpened()


class DualCameraManager:
    """
    DUAL CAMERA POTHOLE DETECTION: Top + Bottom Views
    
    Similar to blind spot detector but for pothole detection:
    - Two camera threads: Top camera + Bottom camera
    - Two AI threads: Pothole detection for each view
    - Frame skipping: Process every 3rd frame for efficiency
    - MJPEG streaming: Direct binary, no base64
    - Single camera mode: Only opens one camera for less Jetson load
    - Camera mode: 'top', 'bottom', or 'both'
    
    Result: Smooth dual camera pothole detection!
    """
    
    def __init__(self, top_cam_id=0, bottom_cam_id=2, camera_mode='top'):
        """
        Initialize dual camera manager
        
        Args:
            top_cam_id: Camera ID for top view (default: 0)
            bottom_cam_id: Camera ID for bottom view (default: 2)
            camera_mode: 'top', 'bottom', or 'both' (default: 'top')
        """
        self.top_cam_id = top_cam_id
        self.bottom_cam_id = bottom_cam_id
        self.camera_mode = camera_mode  # 'top', 'bottom', or 'both'
        
        # Camera captures
        self.top_cap = None
        self.bottom_cap = None
        self.top_threaded_cam = None   # ThreadedCamera wrappers
        self.bottom_threaded_cam = None
        self._owns_cameras = True      # If False, stop() won't release cameras (pool mode)
        
        # Thread-safe control
        self.is_running = False
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        
        # Thread references
        self._top_video_thread = None
        self._bottom_video_thread = None
        self._top_ai_thread = None
        self._bottom_ai_thread = None
        
        # Shared buffers for each camera
        self.top_latest_frame = None
        self.top_encoded_frame = None
        self.top_pothole_detected = False
        self.top_current_mask = None
        
        self.bottom_latest_frame = None
        self.bottom_encoded_frame = None
        self.bottom_pothole_detected = False
        self.bottom_current_mask = None
        
        # Detection smoothing for each camera
        self.top_detection_history = []
        self.bottom_detection_history = []
        self.detection_history_size = 3
        self.min_detections_to_start = 2
        self.min_detections_to_continue = 1
        self.top_is_currently_detecting = False
        self.bottom_is_currently_detecting = False
        self.top_frames_since_detection = 0
        self.bottom_frames_since_detection = 0
        self.detection_persistence = 5
        
        # Detect Jetson
        self.is_jetson = self._detect_jetson_nano()
        
        # Get global detector (shared between cameras)
        # CRITICAL: If detector not loaded yet, it will be None - we'll load it in start()
        self.detector = _global_detector
        if self.detector is None:
            print("    Detector not yet loaded - will load on start()")
        
        # Performance settings
        if self.is_jetson:
            if self.detector and hasattr(self.detector, 'device') and self.detector.device == 'cuda':
                self.jpeg_quality = 60
            else:
                self.jpeg_quality = 55
        else:
            self.jpeg_quality = 70
        
        print(f" Dual Camera Pothole Manager initialized:")
        print(f"   Camera mode: {self.camera_mode}")
        print(f"   Top camera: {top_cam_id}, Bottom camera: {bottom_cam_id}")
        print(f"   Platform: {'Jetson' if self.is_jetson else 'Desktop'}")
    
    def _detect_jetson_nano(self):
        """Detect if running on Jetson"""
        try:
            if os.path.exists('/etc/nv_tegra_release'):
                return True
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read().lower()
                return 'jetson' in model or 'tegra' in model
        except:
            return False
    
    def set_cameras(self, top_tcam=None, bottom_tcam=None):
        """
        Provide pre-opened ThreadedCameras from the camera pool.
        When set, start() skips _open_cameras() and stop() skips camera release.
        """
        if top_tcam is not None:
            self.top_threaded_cam = top_tcam
        if bottom_tcam is not None:
            self.bottom_threaded_cam = bottom_tcam
        self._owns_cameras = False
    
    def _open_cameras(self):
        """Open cameras based on camera_mode"""
        from app.services.camera_manager import acquire_camera_lock
        
        # Acquire camera lock
        if not acquire_camera_lock("pothole", timeout=5.0):
            print(" Could not acquire camera lock")
            return False
        
        success = True
        
        # Open cameras based on mode
        if self.camera_mode in ['top', 'both']:
            print(f" Opening top camera {self.top_cam_id}...")
            if not self._open_single_camera(self.top_cam_id, 'top'):
                print(f" Failed to open top camera")
                success = False
        
        if self.camera_mode in ['bottom', 'both']:
            print(f" Opening bottom camera {self.bottom_cam_id}...")
            if not self._open_single_camera(self.bottom_cam_id, 'bottom'):
                print(f" Failed to open bottom camera")
                success = False
        
        return success
    
    def _open_single_camera(self, camera_id, position):
        """Open a single camera (top or bottom)"""
        from app.services.camera_manager import timeout_read
        
        pipelines = get_camera_pipeline(camera_id)
        
        for idx, (pipeline, backend) in enumerate(pipelines):
            try:
                if idx > 0:
                    time.sleep(0.3)
                
                if backend is None:
                    cap = cv2.VideoCapture(pipeline)
                else:
                    cap = cv2.VideoCapture(pipeline, backend)
                
                if not cap.isOpened():
                    if cap:
                        cap.release()
                    continue
                
                # Set properties
                if backend not in [cv2.CAP_GSTREAMER, None]:
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        # Increase FPS to 60 for Jetson if supported
                        if self.is_jetson:
                            cap.set(cv2.CAP_PROP_FPS, 60)
                        else:
                            cap.set(cv2.CAP_PROP_FPS, 30)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    except:
                        pass
                
                # Test read with timeout (prevents blocking if old cap still holds device)
                success = False
                for attempt in range(3):
                    ret, frame = timeout_read(cap, timeout=3.0)
                    if ret and frame is not None and frame.size > 0:
                        success = True
                        break
                    time.sleep(0.1)
                
                if success:
                    if position == 'top':
                        self.top_cap = cap
                        # Wrap in ThreadedCamera for always-latest frame reads
                        from app.services.camera_manager import ThreadedCamera
                        self.top_threaded_cam = ThreadedCamera(cap)
                    else:
                        self.bottom_cap = cap
                        from app.services.camera_manager import ThreadedCamera
                        self.bottom_threaded_cam = ThreadedCamera(cap)
                    print(f" {position.capitalize()} camera opened (ThreadedCamera active)")
                    return True
                else:
                    cap.release()
            except Exception as e:
                print(f"Failed: {e}")
                continue
        
        return False
    
    def start(self):
        """Start camera threads based on camera_mode"""
        if self.is_running:
            return True
        
        # CRITICAL: Ensure detector is loaded before starting AI threads
        global _global_detector
        if self.detector is None:
            print("   Loading pothole detection model...")
            # Try to get the model path from config
            try:
                from app.config import Config
                model_path = Config.MODEL_PATH
                self.detector = get_global_detector(model_path)
            except Exception as e:
                print(f"    Failed to load detector: {e}")
                return False
        
        # Pool mode: cameras already provided via set_cameras()
        # Legacy mode: open cameras ourselves
        has_pool_cameras = not self._owns_cameras and (
            self.top_threaded_cam is not None or self.bottom_threaded_cam is not None
        )
        
        if not has_pool_cameras:
            if not self._open_cameras():
                from app.services.camera_manager import release_camera_lock
                release_camera_lock("pothole")
                return False
        
        #  GUARD: Check if we were nuked during camera open (fast-switch race).
        if self._stop_event.is_set():
            print(" Pothole DualCam: Aborted - nuked during camera open (fast-switch)")
            from app.services.camera_manager import force_release_camera, release_camera_lock
            for tcam_attr in ('top_threaded_cam', 'bottom_threaded_cam'):
                tcam = getattr(self, tcam_attr, None)
                if tcam:
                    force_release_camera(tcam, f"pothole-{tcam_attr}-aborted")
                    setattr(self, tcam_attr, None)
            for cap_attr in ('top_cap', 'bottom_cap'):
                cap = getattr(self, cap_attr, None)
                if cap:
                    force_release_camera(cap, f"pothole-{cap_attr}-aborted")
                    setattr(self, cap_attr, None)
            release_camera_lock("pothole")
            return False
        
        self.is_running = True
        self._stop_event.clear()
        
        # Start threads based on camera_mode
        if self.camera_mode in ['top', 'both']:
            self._top_video_thread = threading.Thread(target=self._top_video_loop, daemon=True)
            self._top_video_thread.start()
            self._top_ai_thread = threading.Thread(target=self._top_ai_loop, daemon=True)
            self._top_ai_thread.start()
            print(" Top camera threads started")
        
        if self.camera_mode in ['bottom', 'both']:
            self._bottom_video_thread = threading.Thread(target=self._bottom_video_loop, daemon=True)
            self._bottom_video_thread.start()
            self._bottom_ai_thread = threading.Thread(target=self._bottom_ai_loop, daemon=True)
            self._bottom_ai_thread.start()
            print(" Bottom camera threads started")
        
        return True
    
    def _top_video_loop(self):
        """Video streaming loop for top camera — ThreadedCamera + SocketIO"""
        frame_counter = 0
        last_gc = time.time()
        last_frame_id = 0
        last_ws_emit = 0
        ws_emit_interval = 0.040 if self.is_jetson else 0.030  # 25fps Jetson, ~33fps desktop
        
        while self.is_running and not self._stop_event.is_set():
            tcam = self.top_threaded_cam
            if tcam is None or not tcam.isOpened():
                if self._stop_event.wait(timeout=0.01):
                    break
                continue
            
            # Garbage collection
            current_time = time.time()
            if current_time - last_gc > 10.0:
                gc.collect()
                if hasattr(self.detector, 'device') and self.detector.device == 'cuda':
                    torch.cuda.empty_cache()
                last_gc = current_time
            
            # Read latest frame from ThreadedCamera (non-blocking)
            current_fid = tcam.frame_id
            if current_fid == last_frame_id:
                if self._stop_event.wait(timeout=0.002):
                    break
                continue
            last_frame_id = current_fid
            
            ret, frame = tcam.read()
            if not ret or frame is None:
                if self._stop_event.wait(timeout=0.001):
                    break
                continue
            
            frame = frame.copy()
            frame_counter += 1
            
            # Save for AI thread
            with self.lock:
                self.top_latest_frame = frame
                current_mask = self.top_current_mask
            
            if self._stop_event.is_set():
                del frame
                break
            
            # Apply overlay
            if current_mask is not None:
                color_mask = np.zeros_like(frame)
                color_mask[current_mask > 0] = [0, 0, 255]
                overlay_frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
            else:
                overlay_frame = frame
            
            # Resize for Jetson
            if self.is_jetson:
                overlay_frame = cv2.resize(overlay_frame, (480, 360), interpolation=cv2.INTER_NEAREST)
            
            # Encode
            encode_param = [
                int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality,
                int(cv2.IMWRITE_JPEG_OPTIMIZE), 1
            ]
            ret, buffer = cv2.imencode('.jpg', overlay_frame, encode_param)
            del overlay_frame
            
            if ret:
                frame_bytes = buffer.tobytes()
                del buffer
                
                with self.lock:
                    if self.top_encoded_frame is not None:
                        del self.top_encoded_frame
                    self.top_encoded_frame = frame_bytes
                
                # Push frame via SocketIO (rate-limited)
                now = time.time()
                if now - last_ws_emit >= ws_emit_interval:
                    from app.services.camera_manager import emit_ws_event
                    emit_ws_event('pothole_top_frame', frame_bytes)
                    last_ws_emit = now
        
        print(" Top video thread exiting")
    
    def _bottom_video_loop(self):
        """Video streaming loop for bottom camera — ThreadedCamera + SocketIO"""
        frame_counter = 0
        last_gc = time.time()
        last_frame_id = 0
        last_ws_emit = 0
        ws_emit_interval = 0.040 if self.is_jetson else 0.030
        
        while self.is_running and not self._stop_event.is_set():
            tcam = self.bottom_threaded_cam
            if tcam is None or not tcam.isOpened():
                if self._stop_event.wait(timeout=0.01):
                    break
                continue
            
            # Garbage collection
            current_time = time.time()
            if current_time - last_gc > 10.0:
                gc.collect()
                if hasattr(self.detector, 'device') and self.detector.device == 'cuda':
                    torch.cuda.empty_cache()
                last_gc = current_time
            
            # Read latest frame from ThreadedCamera
            current_fid = tcam.frame_id
            if current_fid == last_frame_id:
                if self._stop_event.wait(timeout=0.002):
                    break
                continue
            last_frame_id = current_fid
            
            ret, frame = tcam.read()
            if not ret or frame is None:
                if self._stop_event.wait(timeout=0.001):
                    break
                continue
            
            frame = frame.copy()
            frame_counter += 1
            
            # Save for AI thread
            with self.lock:
                self.bottom_latest_frame = frame
                current_mask = self.bottom_current_mask
            
            if self._stop_event.is_set():
                del frame
                break
            
            # Apply overlay
            if current_mask is not None:
                color_mask = np.zeros_like(frame)
                color_mask[current_mask > 0] = [0, 0, 255]
                overlay_frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
            else:
                overlay_frame = frame
            
            # Resize for Jetson
            if self.is_jetson:
                overlay_frame = cv2.resize(overlay_frame, (480, 360), interpolation=cv2.INTER_NEAREST)
            
            # Encode
            encode_param = [
                int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality,
                int(cv2.IMWRITE_JPEG_OPTIMIZE), 1
            ]
            ret, buffer = cv2.imencode('.jpg', overlay_frame, encode_param)
            del overlay_frame
            
            if ret:
                frame_bytes = buffer.tobytes()
                del buffer
                
                with self.lock:
                    if self.bottom_encoded_frame is not None:
                        del self.bottom_encoded_frame
                    self.bottom_encoded_frame = frame_bytes
                
                # Push frame via SocketIO (rate-limited)
                now = time.time()
                if now - last_ws_emit >= ws_emit_interval:
                    from app.services.camera_manager import emit_ws_event
                    emit_ws_event('pothole_bottom_frame', frame_bytes)
                    last_ws_emit = now
        
        print(" Bottom video thread exiting")
    
    def _top_ai_loop(self):
        """AI inference loop for top camera - JETSON OPTIMIZED"""
        frame_counter = 0
        
        # Jetson: Process every 4th frame, PC: every 2nd frame (pothole needs higher accuracy)
        skip_count = 4 if self.is_jetson else 2
        
        while self.is_running and not self._stop_event.is_set():
            if self._stop_event.is_set():
                break
            
            # Frame skipping for Jetson optimization
            frame_counter += 1
            if frame_counter % skip_count != 0:
                if self._stop_event.wait(timeout=0.01):
                    break
                continue
            
            frame_small = None
            original_h, original_w = 0, 0
            
            with self.lock:
                if self.top_latest_frame is None:
                    pass
                else:
                    # Jetson-optimized: Smaller frame = faster inference
                    if self.is_jetson:
                        ai_size = (256, 192) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (128, 96)
                    else:
                        ai_size = (320, 240) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (160, 120)
                    frame_small = cv2.resize(self.top_latest_frame, ai_size, interpolation=cv2.INTER_LINEAR)
                    original_h, original_w = self.top_latest_frame.shape[:2]
            
            if frame_small is None:
                if self._stop_event.wait(timeout=0.005):
                    break
                continue
            
            if self._stop_event.is_set():
                del frame_small
                break
            
            # Run detection
            mask = self.detector.detect(frame_small)
            mask_full = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # Check detection
            pothole_pixels = np.sum(mask_full > 0)
            total_pixels = mask_full.shape[0] * mask_full.shape[1]
            is_detected = (pothole_pixels / total_pixels) > 0.005
            
            # Smoothing
            self.top_detection_history.append(is_detected)
            if len(self.top_detection_history) > self.detection_history_size:
                self.top_detection_history.pop(0)
            
            detections_count = sum(self.top_detection_history)
            
            # Hysteresis
            from app.services.camera_manager import emit_ws_event
            if not self.top_is_currently_detecting:
                if detections_count >= self.min_detections_to_start:
                    self.top_is_currently_detecting = True
                    self.top_frames_since_detection = 0
                    with self.lock:
                        self.top_current_mask = mask_full
                        self.top_pothole_detected = True
                    emit_ws_event('pothole_status', {
                        'top_detected': True,
                        'bottom_detected': self.bottom_pothole_detected
                    })
            else:
                if detections_count >= self.min_detections_to_continue:
                    self.top_frames_since_detection = 0
                    with self.lock:
                        self.top_current_mask = mask_full
                        self.top_pothole_detected = True
                else:
                    self.top_frames_since_detection += 1
                    if self.top_frames_since_detection > self.detection_persistence:
                        self.top_is_currently_detecting = False
                        with self.lock:
                            self.top_current_mask = None
                            self.top_pothole_detected = False
                        emit_ws_event('pothole_status', {
                            'top_detected': False,
                            'bottom_detected': self.bottom_pothole_detected
                        })
        
        print("🛑 Top AI thread exiting")
    
    def _bottom_ai_loop(self):
        """AI inference loop for bottom camera - JETSON OPTIMIZED"""
        frame_counter = 0
        
        # Jetson: Process every 4th frame, PC: every 2nd frame
        skip_count = 4 if self.is_jetson else 2
        
        while self.is_running and not self._stop_event.is_set():
            if self._stop_event.is_set():
                break
            
            # Frame skipping for Jetson optimization
            frame_counter += 1
            if frame_counter % skip_count != 0:
                if self._stop_event.wait(timeout=0.01):
                    break
                continue
            
            frame_small = None
            original_h, original_w = 0, 0
            
            with self.lock:
                if self.bottom_latest_frame is None:
                    pass
                else:
                    # Jetson-optimized: Smaller frame = faster inference
                    if self.is_jetson:
                        ai_size = (256, 192) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (128, 96)
                    else:
                        ai_size = (320, 240) if (hasattr(self.detector, 'device') and self.detector.device == 'cuda') else (160, 120)
                    frame_small = cv2.resize(self.bottom_latest_frame, ai_size, interpolation=cv2.INTER_LINEAR)
                    original_h, original_w = self.bottom_latest_frame.shape[:2]
            
            if frame_small is None:
                if self._stop_event.wait(timeout=0.005):
                    break
                continue
            
            if self._stop_event.is_set():
                del frame_small
                break
            
            # Run detection
            mask = self.detector.detect(frame_small)
            mask_full = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # Check detection
            pothole_pixels = np.sum(mask_full > 0)
            total_pixels = mask_full.shape[0] * mask_full.shape[1]
            is_detected = (pothole_pixels / total_pixels) > 0.005
            
            # Smoothing
            self.bottom_detection_history.append(is_detected)
            if len(self.bottom_detection_history) > self.detection_history_size:
                self.bottom_detection_history.pop(0)
            
            detections_count = sum(self.bottom_detection_history)
            
            # Hysteresis
            from app.services.camera_manager import emit_ws_event
            if not self.bottom_is_currently_detecting:
                if detections_count >= self.min_detections_to_start:
                    self.bottom_is_currently_detecting = True
                    self.bottom_frames_since_detection = 0
                    with self.lock:
                        self.bottom_current_mask = mask_full
                        self.bottom_pothole_detected = True
                    emit_ws_event('pothole_status', {
                        'top_detected': self.top_pothole_detected,
                        'bottom_detected': True
                    })
            else:
                if detections_count >= self.min_detections_to_continue:
                    self.bottom_frames_since_detection = 0
                    with self.lock:
                        self.bottom_current_mask = mask_full
                        self.bottom_pothole_detected = True
                else:
                    self.bottom_frames_since_detection += 1
                    if self.bottom_frames_since_detection > self.detection_persistence:
                        self.bottom_is_currently_detecting = False
                        with self.lock:
                            self.bottom_current_mask = None
                            self.bottom_pothole_detected = False
                        emit_ws_event('pothole_status', {
                            'top_detected': self.top_pothole_detected,
                            'bottom_detected': False
                        })
        
        print("🛑 Bottom AI thread exiting")
    
    def get_top_encoded_frame(self):
        """Get encoded frame from top camera"""
        with self.lock:
            return self.top_encoded_frame
    
    def get_bottom_encoded_frame(self):
        """Get encoded frame from bottom camera"""
        with self.lock:
            return self.bottom_encoded_frame
    
    def is_top_danger(self):
        """Check if pothole detected in top view"""
        with self.lock:
            return self.top_pothole_detected
    
    def is_bottom_danger(self):
        """Check if pothole detected in bottom view"""
        with self.lock:
            return self.bottom_pothole_detected
    
    def stop(self):
        """Stop all threads and optionally release cameras - FAST for camera switching"""
        print("🛑 Stopping dual camera pothole detection...")
        
        # PHASE 1: Signal threads to stop
        self.is_running = False
        self._stop_event.set()
        
        from app.services.camera_manager import force_release_camera, release_camera_lock
        
        try:
            threads = [
                ('top_video', self._top_video_thread),
                ('bottom_video', self._bottom_video_thread),
                ('top_ai', self._top_ai_thread),
                ('bottom_ai', self._bottom_ai_thread)
            ]
            
            # PHASE 2: Quick wait with shared 0.5s deadline
            deadline = time.time() + 0.5
            for name, thread in threads:
                if thread is not None and thread.is_alive():
                    remaining = max(0.05, deadline - time.time())
                    thread.join(timeout=remaining)
            
            # PHASE 3: Release cameras ONLY if we own them (not pool mode)
            if self._owns_cameras:
                if self.top_threaded_cam is not None:
                    self.top_threaded_cam.release()
                    self.top_threaded_cam = None
                if self.bottom_threaded_cam is not None:
                    self.bottom_threaded_cam.release()
                    self.bottom_threaded_cam = None
                
                if self.top_cap is not None:
                    force_release_camera(self.top_cap, "pothole_top")
                    self.top_cap = None
                
                if self.bottom_cap is not None:
                    force_release_camera(self.bottom_cap, "pothole_bottom")
                    self.bottom_cap = None
            else:
                # Pool mode: just detach references, don't release cameras
                self.top_threaded_cam = None
                self.bottom_threaded_cam = None
                self.top_cap = None
                self.bottom_cap = None
            
            # PHASE 4: Brief final join for threads that were stuck on cap.grab()
            for name, thread in threads:
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.15)
                    if thread.is_alive():
                        print(f"⚠️ {name} thread abandoned (daemon)")
            
            # Clear thread references
            self._top_video_thread = None
            self._bottom_video_thread = None
            self._top_ai_thread = None
            self._bottom_ai_thread = None
        
        except Exception as e:
            print(f"❌ Error during dual pothole stop cleanup: {e}")
        
        finally:
            # Release camera lock only if we owned cameras
            if self._owns_cameras:
                release_camera_lock("pothole")
        
        # Clear buffers
        try:
            with self.lock:
                self.top_latest_frame = None
                self.top_encoded_frame = None
                self.top_current_mask = None
                self.top_pothole_detected = False
                
                self.bottom_latest_frame = None
                self.bottom_encoded_frame = None
                self.bottom_current_mask = None
                self.bottom_pothole_detected = False
        except Exception:
            pass
        
        # Clear detection history
        self.top_detection_history = []
        self.bottom_detection_history = []
        self.top_is_currently_detecting = False
        self.bottom_is_currently_detecting = False
        
        # Cleanup
        gc.collect()
        if hasattr(self.detector, 'device') and self.detector.device == 'cuda':
            torch.cuda.empty_cache()
        
        if self.is_jetson:
            time.sleep(0.1)
        
        print("✓ Dual camera pothole detection stopped")
    
    def is_active(self):
        """Check if manager is active"""
        return self.is_running
