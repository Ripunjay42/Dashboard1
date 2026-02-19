/**
 * Electron Preload Script — Experience Centre Dashboard
 * =====================================================
 * Exposes a minimal API to the renderer (React app) via contextBridge.
 * Keeps contextIsolation: true for security.
 */

const { contextBridge } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  // Platform info
  isElectron: true,
  platform: process.platform,
  isJetson: require('fs').existsSync('/etc/nv_tegra_release'),

  // Performance hint: tell React we're running natively
  nativePerformance: true,
});
