import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(),
    tailwindcss(),
  ],
  // Use relative paths so Electron can load from file:// protocol
  base: './',
  // Treat 3D models as files, not JavaScript
  assetsInclude: ['**/*.glb'],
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
  build: {
    // Optimize for Electron (native platform)
    target: 'chrome120',
    outDir: 'dist',
    assetsDir: 'assets',
    // Inline small assets for fewer file reads
    assetsInlineLimit: 8192,
    rollupOptions: {
      output: {
        // Compact chunk names
        manualChunks: undefined,
      },
    },
  },
})
