#!/bin/bash
#═══════════════════════════════════════════════════════════════
#  START SCRIPT — Experience Centre Dashboard
#═══════════════════════════════════════════════════════════════
#  Starts Flask backend + Electron app (GPU-accelerated).
#  On non-Jetson: falls back to Vite dev server in browser.
#  Press Ctrl+C to stop everything.
#═══════════════════════════════════════════════════════════════

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/Backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
VENV_DIR="$BACKEND_DIR/venv"

# ─── Live uplink to the HPC digital twin (DMS mode) ───────────
# Edit these once. Anything already exported in the environment wins.
export LIVE_ENABLED="${LIVE_ENABLED:-true}"
export LIVE_TRANSPORT="${LIVE_TRANSPORT:-ssh}"
export LIVE_SSH_HOST="${LIVE_SSH_HOST:-192.168.2.27}"
# export LIVE_SSH_HOST="${LIVE_SSH_HOST:-10.182.5.170}"
export LIVE_SSH_PORT="${LIVE_SSH_PORT:-2255}"
export LIVE_SSH_USER="${LIVE_SSH_USER:-automotive}"
export LIVE_SSH_KEY="${LIVE_SSH_KEY:-$HOME/.ssh/id_adas}"
export LIVE_REMOTE_DIR="${LIVE_REMOTE_DIR:-DT/adas_project/live/inbox}"   # "dt/..." if the HPC folder is lower-case
export LIVE_DEVICE_ID="${LIVE_DEVICE_ID:-rickshaw-1}"
export LIVE_VEHICLE="${LIVE_VEHICLE:-rickshaw}"
export LIVE_FPS="${LIVE_FPS:-3}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# PIDs to track for cleanup
BACKEND_PID=""
FRONTEND_PID=""
ELECTRON_PID=""

cleanup() {
    echo ""
    echo -e "${YELLOW}  Shutting down...${NC}"
    
    if [ -n "$ELECTRON_PID" ] && kill -0 "$ELECTRON_PID" 2>/dev/null; then
        kill "$ELECTRON_PID" 2>/dev/null
        wait "$ELECTRON_PID" 2>/dev/null
        echo -e "${GREEN}  [OK] Electron stopped${NC}"
    fi
    
    if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID" 2>/dev/null
        wait "$FRONTEND_PID" 2>/dev/null
        echo -e "${GREEN}  [OK] Frontend stopped${NC}"
    fi
    
    if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID" 2>/dev/null
        wait "$BACKEND_PID" 2>/dev/null
        echo -e "${GREEN}  [OK] Backend stopped${NC}"
    fi
    
    # Kill any orphaned processes on our ports
    lsof -ti:5000 2>/dev/null | xargs -r kill 2>/dev/null || true
    lsof -ti:5173 2>/dev/null | xargs -r kill 2>/dev/null || true
    
    echo -e "${GREEN}  [OK] All services stopped. Bye!${NC}"
    echo ""
    exit 0
}

trap cleanup SIGINT SIGTERM EXIT

# ─── Pre-flight checks ───────────────────────────────────────
echo ""
echo "╔═══════════════════════════════════════════════════════╗"
echo "║   Experience Centre Dashboard — Starting...           ║"
echo "╚═══════════════════════════════════════════════════════╝"
echo ""

# Detect Jetson
IS_JETSON=false
if [ -f /etc/nv_tegra_release ]; then
    IS_JETSON=true
    echo -e "${GREEN}  Jetson detected — will use Electron (GPU-accelerated)${NC}"
else
    echo -e "${YELLOW}  Desktop detected — using Vite dev server (browser mode)${NC}"
fi

# Check venv exists
if [ ! -d "$VENV_DIR" ]; then
    echo -e "${RED}  [ERROR] Virtual environment not found at $VENV_DIR${NC}"
    echo -e "${YELLOW}     Run ./setup.sh first!${NC}"
    exit 1
fi

# Check frontend node_modules
if [ ! -d "$FRONTEND_DIR/node_modules" ]; then
    echo -e "${RED}  [ERROR] Frontend dependencies not installed.${NC}"
    echo -e "${YELLOW}     Run ./setup.sh first!${NC}"
    exit 1
fi

# Check camera config
if [ -f "$PROJECT_DIR/scripts/camera_config.json" ]; then
    CAM_COUNT=$(python3 -c "import json; c=json.load(open('$PROJECT_DIR/scripts/camera_config.json')); print(len(c.get('cameras',{})))" 2>/dev/null || echo 0)
    echo -e "${GREEN}  Camera config: $CAM_COUNT camera(s) configured${NC}"
else
    echo -e "${YELLOW}  [!] No camera config found — using default indexes${NC}"
    echo -e "${YELLOW}     Run: python scripts/scan_cameras.py${NC}"
fi

# ─── Kill anything already on our ports ───────────────────────
echo ""
echo -e "${CYAN}  Clearing ports 5000 & 5173...${NC}"
lsof -ti:5000 2>/dev/null | xargs -r kill 2>/dev/null || true
lsof -ti:5173 2>/dev/null | xargs -r kill 2>/dev/null || true
sleep 1

# ─── Activate venv ───────────────────────────────────────────
source "$VENV_DIR/bin/activate"

# ─── Set Jetson performance mode ─────────────────────────────
if [ "$IS_JETSON" = true ]; then
    sudo nvpmodel -m 1 2>/dev/null || true   # 0 = 15W, 1 = 25W, 2 = MAXN SUPER
    sudo jetson_clocks 2>/dev/null || true
    echo -e "${GREEN}  [OK] Jetson 25W power mode set${NC}"
fi

# ─── Get device IP ───────────────────────────────────────────
DEVICE_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
if [ -z "$DEVICE_IP" ]; then
    DEVICE_IP="localhost"
fi

# ─── Start Backend ───────────────────────────────────────────
echo ""
echo -e "${CYAN}  Starting Flask backend on port 5000...${NC}"

cd "$BACKEND_DIR"
python run.py > /tmp/dashboard_backend.log 2>&1 &
BACKEND_PID=$!

# Wait for backend to be ready
echo -n "  Waiting for backend"
for i in $(seq 1 30); do
    if curl -s http://127.0.0.1:5000/ >/dev/null 2>&1; then
        echo ""
        echo -e "${GREEN}  [OK] Backend running (PID $BACKEND_PID)${NC}"
        break
    fi
    echo -n "."
    sleep 1
done

# Check if backend is still alive
if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo ""
    echo -e "${RED}  [ERROR] Backend failed to start! Check /tmp/dashboard_backend.log${NC}"
    tail -20 /tmp/dashboard_backend.log
    exit 1
fi

# ─── Start Frontend (Electron on Jetson, Vite on Desktop) ────
cd "$FRONTEND_DIR"

if [ "$IS_JETSON" = true ]; then
    # ── JETSON: Build + Launch Electron (GPU-accelerated kiosk) ──
    echo ""
    echo -e "${CYAN}  Building frontend for Electron...${NC}"
    
    # Build production bundle (fast, <10s)
    npx vite build > /tmp/dashboard_build.log 2>&1
    if [ $? -ne 0 ]; then
        echo -e "${RED}  [ERROR] Frontend build failed! Check /tmp/dashboard_build.log${NC}"
        tail -20 /tmp/dashboard_build.log
        exit 1
    fi
    echo -e "${GREEN}  [OK] Frontend built${NC}"
    
    echo -e "${CYAN}  Launching Electron (GPU-accelerated)...${NC}"
    
    # Launch Electron with GPU flags for Jetson
    npx electron . \
        --enable-gpu-rasterization \
        --ignore-gpu-blocklist \
        --enable-zero-copy \
        --disable-software-rasterizer \
        --enable-accelerated-video-decode \
        --disable-frame-rate-limit \
        --disable-gpu-vsync \
        > /tmp/dashboard_electron.log 2>&1 &
    ELECTRON_PID=$!
    
    sleep 2
    
    if kill -0 "$ELECTRON_PID" 2>/dev/null; then
        echo -e "${GREEN}  [OK] Electron running (PID $ELECTRON_PID) — GPU accelerated${NC}"
    else
        echo -e "${RED}  [ERROR] Electron failed to start! Check /tmp/dashboard_electron.log${NC}"
        tail -20 /tmp/dashboard_electron.log
        # Fall back to browser mode
        echo -e "${YELLOW}  Falling back to browser mode...${NC}"
        IS_JETSON=false
    fi
fi

if [ "$IS_JETSON" = false ]; then
    # ── DESKTOP: Vite dev server (browser mode) ──
    echo ""
    echo -e "${CYAN}  Starting Vite frontend dev server on port 5173...${NC}"
    
    npx vite --host 0.0.0.0 --port 5173 > /tmp/dashboard_frontend.log 2>&1 &
    FRONTEND_PID=$!
    
    # Wait for frontend to be ready
    echo -n "  Waiting for frontend"
    for i in $(seq 1 20); do
        if curl -s http://127.0.0.1:5173/ >/dev/null 2>&1; then
            echo ""
            echo -e "${GREEN}  [OK] Frontend running (PID $FRONTEND_PID)${NC}"
            break
        fi
        echo -n "."
        sleep 1
    done
    
    if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
        echo ""
        echo -e "${RED}  [ERROR] Frontend failed to start! Check /tmp/dashboard_frontend.log${NC}"
        tail -20 /tmp/dashboard_frontend.log
        cleanup
        exit 1
    fi
fi

# ─── Dashboard info ──────────────────────────────────────────
DASHBOARD_URL="http://${DEVICE_IP}:5173"

echo ""
echo "╔═══════════════════════════════════════════════════════╗"
echo "║              DASHBOARD IS RUNNING                     ║"
echo "╠═══════════════════════════════════════════════════════╣"
echo "║                                                       ║"

if [ -n "$ELECTRON_PID" ] && kill -0 "$ELECTRON_PID" 2>/dev/null; then
echo -e "║  ${BOLD}Mode: ELECTRON (GPU-accelerated)${NC}                    ║"
echo -e "║  ${GREEN}  → Native window, fullscreen, 60 FPS${NC}              ║"
else
echo -e "║  ${BOLD}Mode: BROWSER (Vite dev server)${NC}                     ║"
echo -e "║  ${CYAN}  → ${DASHBOARD_URL}${NC}"
echo -e "║  ${CYAN}  → http://localhost:5173${NC}                           ║"
fi

echo "║                                                       ║"
echo -e "║  Backend API:  ${CYAN}http://${DEVICE_IP}:5000${NC}"
echo -e "║  WebSocket:    ${CYAN}ws://${DEVICE_IP}:5000/socket.io/${NC}"
echo "║                                                       ║"
echo -e "║  ${YELLOW}Press Ctrl+C to stop all services${NC}                  ║"
echo "║                                                       ║"
echo "╚═══════════════════════════════════════════════════════╝"
echo ""

# Try to open browser if in browser mode (non-Jetson)
if [ -z "$ELECTRON_PID" ] || ! kill -0 "$ELECTRON_PID" 2>/dev/null; then
    if command -v xdg-open &>/dev/null && [ -n "$DISPLAY" ]; then
        xdg-open "$DASHBOARD_URL" 2>/dev/null &
        echo -e "${GREEN}  [OK] Browser opened automatically${NC}"
    elif command -v chromium-browser &>/dev/null && [ -n "$DISPLAY" ]; then
        chromium-browser "$DASHBOARD_URL" 2>/dev/null &
        echo -e "${GREEN}  [OK] Chromium opened automatically${NC}"
    elif command -v firefox &>/dev/null && [ -n "$DISPLAY" ]; then
        firefox "$DASHBOARD_URL" 2>/dev/null &
        echo -e "${GREEN}  [OK] Firefox opened automatically${NC}"
    fi
fi

echo ""
echo -e "${CYAN}  ── Live logs (backend) ──${NC}"
echo ""

# Tail backend logs so user sees activity; keeps script alive
tail -f /tmp/dashboard_backend.log &
TAIL_PID=$!

# Wait for Electron or Backend to exit
if [ -n "$ELECTRON_PID" ] && kill -0 "$ELECTRON_PID" 2>/dev/null; then
    wait $ELECTRON_PID 2>/dev/null
else
    wait $BACKEND_PID 2>/dev/null
fi
