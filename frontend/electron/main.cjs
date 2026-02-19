/**
 * Electron Main Process — Experience Centre Dashboard
 * ====================================================
 * GPU-accelerated native window for Jetson Orin Nano.
 * Loads the Vite-built React app or connects to Vite dev server.
 *
 * Performance flags:
 *   --enable-gpu-rasterization   → pushes compositing to GPU
 *   --ignore-gpu-blocklist       → Jetson GPU is not in Chromium's blocklist
 *   --enable-zero-copy           → avoids extra frame copies
 *   --disable-software-rasterizer→ forces hardware path
 */

const { app, BrowserWindow, session } = require('electron');
const path = require('path');
const fs = require('fs');

// ─── GPU / Performance flags (applied before app.ready) ──────
app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-zero-copy');
app.commandLine.appendSwitch('disable-software-rasterizer');
app.commandLine.appendSwitch('enable-accelerated-video-decode');
app.commandLine.appendSwitch('enable-native-gpu-memory-buffers');
// Disable frame rate throttling for smooth 60 FPS
app.commandLine.appendSwitch('disable-frame-rate-limit');
app.commandLine.appendSwitch('disable-gpu-vsync');
// Reduce latency
app.commandLine.appendSwitch('disable-background-timer-throttling');
app.commandLine.appendSwitch('disable-renderer-backgrounding');

// Detect if running on Jetson
const IS_JETSON = fs.existsSync('/etc/nv_tegra_release');

// Determine if we're in dev mode (Vite dev server running)
const isDev = process.env.ELECTRON_DEV === 'true' || process.argv.includes('--dev');
const VITE_DEV_URL = process.env.VITE_DEV_URL || 'http://localhost:5173';

let mainWindow = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1920,
    height: 1080,
    fullscreen: IS_JETSON,           // fullscreen on Jetson, windowed on desktop
    frame: !IS_JETSON,               // frameless on Jetson for kiosk mode
    autoHideMenuBar: true,
    backgroundColor: '#000000',      // black background (no white flash)
    show: false,                     // show after ready-to-show
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      nodeIntegration: false,
      contextIsolation: true,
      // Hardware acceleration
      offscreen: false,
      backgroundThrottling: false,   // keep rendering at full speed in background
    },
  });

  // Show window when content is painted (avoids white flash)
  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
    if (IS_JETSON) {
      mainWindow.setFullScreen(true);
    }
  });

  // Load content
  if (isDev) {
    console.log(`[Electron] Loading Vite dev server: ${VITE_DEV_URL}`);
    mainWindow.loadURL(VITE_DEV_URL);
  } else {
    // Production: load the built index.html
    const distPath = path.join(__dirname, '..', 'dist', 'index.html');
    if (fs.existsSync(distPath)) {
      console.log(`[Electron] Loading production build: ${distPath}`);
      mainWindow.loadFile(distPath);
    } else {
      // Fallback to Vite dev server if dist doesn't exist
      console.log(`[Electron] dist/index.html not found, falling back to ${VITE_DEV_URL}`);
      mainWindow.loadURL(VITE_DEV_URL);
    }
  }

  // Allow CORS for backend API calls (Flask on :5000)
  session.defaultSession.webRequest.onBeforeSendHeaders((details, callback) => {
    callback({ requestHeaders: { ...details.requestHeaders, Origin: '*' } });
  });

  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    callback({
      responseHeaders: {
        ...details.responseHeaders,
        'Access-Control-Allow-Origin': ['*'],
      },
    });
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  // Jetson: disable DevTools in production for performance
  if (!isDev) {
    mainWindow.webContents.on('devtools-opened', () => {
      mainWindow.webContents.closeDevTools();
    });
  }
}

// ─── App lifecycle ───────────────────────────────────────────
app.whenReady().then(() => {
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  // On macOS, keep app alive; everywhere else, quit
  if (process.platform !== 'darwin') {
    // Send cleanup beacon to backend before quitting
    const http = require('http');
    const req = http.request(
      { hostname: '127.0.0.1', port: 5000, path: '/api/cleanup/force', method: 'POST' },
      () => { app.quit(); }
    );
    req.on('error', () => { app.quit(); });
    req.end();

    // Force quit after 2 seconds if request hangs
    setTimeout(() => app.quit(), 2000);
  }
});
