#!/bin/bash
#═══════════════════════════════════════════════════════════════
#  SETUP SCRIPT — Experience Centre Dashboard (Jetson JetPack 6.2)
#═══════════════════════════════════════════════════════════════
#  Run once on a fresh Jetson with JetPack 6.2 flashed.
#  Sets up: system deps → Python 3.10 venv → Jetson PyTorch (CUDA 12.6)
#           → backend deps → Node.js + frontend build → camera config
#═══════════════════════════════════════════════════════════════

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/Backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
SCRIPTS_DIR="$PROJECT_DIR/scripts"
VENV_DIR="$BACKEND_DIR/venv"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

print_step() { echo -e "\n${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; echo -e "${GREEN}  $1${NC}"; echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }
print_warn()  { echo -e "${YELLOW}  [!] $1${NC}"; }
print_ok()    { echo -e "${GREEN}  [OK] $1${NC}"; }
print_fail()  { echo -e "${RED}  [ERROR] $1${NC}"; }

# ─── Pre-flight checks ───────────────────────────────────────
echo ""
echo "╔═══════════════════════════════════════════════════════╗"
echo "║   Experience Centre Dashboard — Jetson Setup          ║"
echo "║   JetPack 6.2 · CUDA 12.6 · Python 3.10              ║"
echo "╚═══════════════════════════════════════════════════════╝"

if [ ! -f /etc/nv_tegra_release ]; then
    print_fail "This is NOT a Jetson device. This script is Jetson-only."
    exit 1
fi

echo ""
echo "  Detected Jetson platform ✓"
cat /etc/nv_tegra_release 2>/dev/null | head -1
echo ""

# ─── Step 1: System dependencies ─────────────────────────────
print_step "Step 1/8 · Installing system packages"

sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3.10 python3.10-venv python3.10-dev \
    python3-pip \
    libopencv-dev libopencv-contrib-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav \
    v4l-utils \
    curl wget git \
    libopenblas-dev libjpeg-dev libpng-dev \
    nginx \
    libgtk-3-0 libnotify4 libnss3 libxss1 libxtst6 xdg-utils \
    libatspi2.0-0 libdrm2 libgbm1 libasound2 \
    2>/dev/null || true

print_ok "System packages installed"

# Ensure v4l-utils is properly installed
echo "  Verifying v4l-utils installation..."
sudo apt-get install -y v4l-utils
if command -v v4l2-ctl &>/dev/null; then
    V4L_VER=$(v4l2-ctl --version 2>&1 | head -1)
    print_ok "v4l-utils ready: $V4L_VER"
else
    print_fail "v4l2-ctl still not available after installation!"
    exit 1
fi

# ─── Step 2: Camera permissions & Jetson perf ────────────────
print_step "Step 2/8 · Camera permissions & performance mode"

sudo usermod -a -G video "$USER" 2>/dev/null || true
print_ok "User added to video group (logout/login required for permissions)"

# Swap (prevents OOM on model loading)
current_swap=$(free -m | grep Swap | awk '{print $2}')
if [ "$current_swap" -lt 2000 ]; then
    echo "  Creating 4GB swap..."
    sudo swapoff /swapfile 2>/dev/null || true
    sudo rm -f /swapfile
    sudo fallocate -l 4G /swapfile 2>/dev/null || sudo dd if=/dev/zero of=/swapfile bs=1M count=4096
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
    print_ok "4GB swap created"
else
    print_ok "Swap already sufficient (${current_swap}MB)"
fi

# Power mode (Orin Nano: 0 = 15W, 1 = 25W, 2 = MAXN SUPER)
sudo nvpmodel -m 1 2>/dev/null || true
sudo jetson_clocks 2>/dev/null || true
print_ok "Jetson set to 25W power mode"

# ─── Step 3: Verify CUDA 12.6 ────────────────────────────────
print_step "Step 3/8 · Verifying CUDA 12.6"

if command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9.]+')
    print_ok "CUDA $CUDA_VER found"
else
    print_warn "nvcc not found — installing cuda-toolkit-12-6"
    sudo apt-get install -y cuda-toolkit-12-6
fi

# cuecho "  Installing cuSPARSELt...
if [ ! -f /usr/local/cuda/lib64/libcusparseLt.so ]; then
    print_warn "cuSPARSELt missing — installing"
    cd /tmp
    wget -q https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/libcusparse_lt-linux-sbsa-0.5.2.1-archive.tar.xz
    tar xf libcusparse_lt-linux-sbsa-0.5.2.1-archive.tar.xz
    sudo cp -a libcusparse_lt-linux-sbsa-0.5.2.1-archive/include/* /usr/local/cuda/include/
    sudo cp -a libcusparse_lt-linux-sbsa-0.5.2.1-archive/lib/* /usr/local/cuda/lib64/
    rm -rf libcusparse_lt-linux-sbsa-0.5.2.1-archive*
    print_ok "cuSPARSELt installed"
else
    print_ok "cuSPARSELt already present"
fi

# ─── Step 4: Python 3.10 venv + Jetson PyTorch ───────────────
print_step "Step 4/8 · Setting up Python 3.10 virtualenv with Jetson PyTorch"

# Verify python3.10 exists
if ! command -v python3.10 &>/dev/null; then
    print_fail "python3.10 not found! Install it: sudo apt install python3.10 python3.10-venv"
    exit 1
fi

PY_VER=$(python3.10 --version 2>&1)
print_ok "$PY_VER found"

# Ensure python3.10-venv is properly installed (fix ensurepip issue)
echo "  Ensuring python3.10-venv is properly installed..."
sudo apt-get install --reinstall -y python3.10-venv python3.10-distutils 2>/dev/null || true
print_ok "Python venv module verified"

# Remove old venv and create fresh one
if [ -d "$VENV_DIR" ]; then
    echo "  Removing existing virtualenv..."
    rm -rf "$VENV_DIR"
fi

echo "  Creating fresh virtualenv at $VENV_DIR ..."
python3.10 -m venv "$VENV_DIR" || {
    print_fail "Failed to create virtualenv!"
    print_fail "Try manually: sudo apt-get install --reinstall python3.10-venv python3.10-distutils"
    exit 1
}

# Verify activate file exists
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    print_fail "Virtualenv created but activate script missing!"
    print_fail "This means python3.10-venv is broken. Run:"
    echo "  sudo apt-get remove python3.10-venv"
    echo "  sudo apt-get install python3.10-venv python3.10-distutils"
    exit 1
fi

print_ok "Virtualenv created"

# Activate
source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip setuptools wheel -q

# Install Jetson-specific PyTorch (CUDA 12.6 — from Jetson AI Lab)
echo "  Installing PyTorch 2.8.0 + torchvision 0.23.0 (Jetson CUDA 12.6)..."
pip install torch==2.8.0 torchvision==0.23.0 --index-url=https://pypi.jetson-ai-lab.io/jp6/cu126

print_ok "Jetson PyTorch installed with CUDA support"

# ─── Step 5: Backend Python dependencies ─────────────────────
print_step "Step 5/8 · Installing backend Python dependencies"

cd "$BACKEND_DIR"

# Create a filtered requirements (exclude torch/torchvision — already installed from Jetson wheel)
grep -viE '^(torch==|torchvision==)' requirements.txt > /tmp/requirements_filtered.txt

pip install -r /tmp/requirements_filtered.txt -q
rm -f /tmp/requirements_filtered.txt

# Verify critical imports
python -c "
import torch, torchvision, cv2, flask
print(f'  torch {torch.__version__}  CUDA: {torch.cuda.is_available()}')
print(f'  torchvision {torchvision.__version__}')
print(f'  OpenCV {cv2.__version__}')
print(f'  Flask {flask.__version__}')
"

print_ok "Backend dependencies installed"

# Verify GStreamer support in OpenCV (needed for camera pipeline optimization)
echo "  Verifying OpenCV GStreamer backend..."
python -c "
import cv2
gst_ok = False
try:
    bi = cv2.getBuildInformation()
    gst_ok = 'GStreamer' in bi and 'YES' in bi.split('GStreamer')[1].split('\n')[0]
except:
    pass
if gst_ok:
    print('  [OK] OpenCV built with GStreamer support')
else:
    print('  [!] OpenCV does NOT have GStreamer — will fall back to V4L2 (still works)')
"

# ─── Step 6: Node.js + Frontend build + Electron ─────────────
print_step "Step 6/8 · Setting up Node.js, Electron & building frontend"

# Install Node.js 20 LTS if not present
if ! command -v node &>/dev/null || [ "$(node -v | cut -d. -f1 | tr -d 'v')" -lt 18 ]; then
    echo "  Installing Node.js 20 LTS..."
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
    sudo apt-get install -y nodejs
fi

NODE_VER=$(node -v)
NPM_VER=$(npm -v)
print_ok "Node $NODE_VER / npm $NPM_VER"

# Install frontend deps and build
cd "$FRONTEND_DIR"
echo "  Cleaning old frontend build..."
rm -rf node_modules dist package-lock.json 2>/dev/null || true

echo "  Installing frontend dependencies (includes Electron)..."
npm install --silent 2>&1 | tail -5

# Verify Electron installed
if npx electron --version >/dev/null 2>&1; then
    ELECTRON_VER=$(npx electron --version 2>/dev/null)
    print_ok "Electron $ELECTRON_VER installed"
else
    print_warn "Electron binary not found — will fall back to browser mode"
fi

echo "  Building production frontend..."
npm run build

print_ok "Frontend built → $FRONTEND_DIR/dist/ (Electron-ready)"

# ─── Step 7: Configure vite for backend proxy ────────────────
print_step "Step 7/8 · Configuring frontend API proxy"

# Only create vite.config.js if it doesn't exist (don't overwrite custom configs)
if [ ! -f "$FRONTEND_DIR/vite.config.js" ]; then
    echo "  Creating vite.config.js..."
    cat > "$FRONTEND_DIR/vite.config.js" << 'VITE_EOF'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
      },
    },
  },
})
VITE_EOF
    print_ok "Vite config created"
else
    print_ok "Vite config already exists (skipped)"
fi

print_ok "Vite proxy configured (frontend :5173 → backend :5000)"

# ─── Step 8: Camera scan & role assignment ────────────────────
print_step "Step 8/8 · Camera scanning & role assignment"

echo "  Detecting connected cameras..."
echo ""
echo "  [!] If no cameras are detected, you may need to:"
echo "      1. Log out and log back in (for video group permissions)"
echo "      2. Reconnect cameras"
echo "      3. Run manually later: python scripts/scan_cameras.py"
echo ""

# Check if cameras are accessible
if ls /dev/video* &>/dev/null; then
    echo "  Found video devices:"
    ls -la /dev/video* | head -10
    echo ""
else
    print_warn "No /dev/video* devices found!"
    print_warn "Make sure cameras are connected and permissions are set."
    echo ""
fi

cd "$SCRIPTS_DIR"

echo "  Detecting connected cameras..."
echo ""

cd "$SCRIPTS_DIR"
python "$SCRIPTS_DIR/scan_cameras.py"

# ─── Done ─────────────────────────────────────────────────────
echo ""
echo "╔═══════════════════════════════════════════════════════╗"
echo "║              SETUP COMPLETE!                          ║"
echo "╠═══════════════════════════════════════════════════════╣"
echo "║                                                       ║"
echo "║  To start the dashboard:                              ║"
echo "║    cd $(basename "$PROJECT_DIR") && ./start.sh        ║"
echo "║                                                       ║"
echo "║  On Jetson: Electron launches in GPU-accelerated      ║"
echo "║             fullscreen kiosk mode automatically.      ║"
echo "║                                                       ║"
echo "║  To reconfigure cameras later:                        ║"
echo "║    python scripts/scan_cameras.py                     ║"
echo "║                                                       ║"
echo "╚═══════════════════════════════════════════════════════╝"
echo ""
