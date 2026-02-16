#!/bin/bash
#═══════════════════════════════════════════════════════════════
#  START SCRIPT — Experience Centre Dashboard
#═══════════════════════════════════════════════════════════════
#  Starts Flask backend + Vite frontend dev server, then
#  prints a clickable link to open in the browser.
#  Press Ctrl+C to stop everything.
#═══════════════════════════════════════════════════════════════

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/Backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
VENV_DIR="$BACKEND_DIR/venv"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# PIDs to track for cleanup
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    echo ""
    echo -e "${YELLOW}  Shutting down...${NC}"
    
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
if [ -f /etc/nv_tegra_release ]; then
    sudo nvpmodel -m 0 2>/dev/null || true
    sudo jetson_clocks 2>/dev/null || true
    echo -e "${GREEN}  [OK] Jetson MAXN performance mode set${NC}"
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

# ─── Start Frontend ──────────────────────────────────────────
echo ""
echo -e "${CYAN}  Starting Vite frontend dev server on port 5173...${NC}"

cd "$FRONTEND_DIR"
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

# ─── Open browser ────────────────────────────────────────────
DASHBOARD_URL="http://${DEVICE_IP}:5173"

echo ""
echo "╔═══════════════════════════════════════════════════════╗"
echo "║              DASHBOARD IS RUNNING                     ║"
echo "╠═══════════════════════════════════════════════════════╣"
echo "║                                                       ║"
echo -e "║  ${BOLD}Open in browser:${NC}                                    ║"
echo -e "║  ${CYAN}  → ${DASHBOARD_URL}${NC}"
echo -e "║  ${CYAN}  → http://localhost:5173${NC}                           ║"
echo "║                                                       ║"
echo -e "║  Backend API:  ${CYAN}http://${DEVICE_IP}:5000${NC}"
echo "║                                                       ║"
echo -e "║  ${YELLOW}Press Ctrl+C to stop all services${NC}                  ║"
echo "║                                                       ║"
echo "╚═══════════════════════════════════════════════════════╝"
echo ""

# Try to open browser on the Jetson desktop (if GUI is available)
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

echo ""
echo -e "${CYAN}  ── Live logs (backend) ──${NC}"
echo ""

# Tail backend logs so user sees activity; keeps script alive
tail -f /tmp/dashboard_backend.log &
TAIL_PID=$!

# Wait forever (until Ctrl+C)
wait $BACKEND_PID 2>/dev/null
