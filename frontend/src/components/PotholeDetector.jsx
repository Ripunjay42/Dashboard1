import React, { useState, useEffect, useRef, useCallback } from 'react';
import { useSocketFrame, useSocketStatus } from '../hooks/useSocket';

const PotholeDetector = ({ onBack }) => {
  const [isActive, setIsActive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMessage, setLoadingMessage] = useState('Initializing cameras...');
  const [error, setError] = useState(null);
  const [topPotholeDetected, setTopPotholeDetected] = useState(false);
  const [bottomPotholeDetected, setBottomPotholeDetected] = useState(false);
  const [viewMode, setViewMode] = useState('top'); // 'top', 'bottom', or 'both'
  const topImgRef = useRef(null);
  const bottomImgRef = useRef(null);
  const API_URL = 'http://localhost:5000/api/pothole';
  const hasStartedRef = useRef(false);
  const isMountedRef = useRef(true);
  const isSwitchingRef = useRef(false);
  const startAbortRef = useRef(null);  // AbortController for pending /start fetch

  // ─── WebSocket frame streams ───
  const topWsActive = isActive && (viewMode === 'top' || viewMode === 'both');
  const bottomWsActive = isActive && (viewMode === 'bottom' || viewMode === 'both');
  useSocketFrame('pothole_top_frame', topImgRef, topWsActive);
  useSocketFrame('pothole_bottom_frame', bottomImgRef, bottomWsActive);

  // ─── WebSocket status stream ───
  const handleStatus = useCallback((data) => {
    if (data.top_detected !== undefined) setTopPotholeDetected(data.top_detected);
    if (data.bottom_detected !== undefined) setBottomPotholeDetected(data.bottom_detected);
  }, []);
  useSocketStatus('pothole_status', handleStatus, isActive);

  useEffect(() => {
    isMountedRef.current = true;
    
    if (!hasStartedRef.current) {
      hasStartedRef.current = true;
      startDetection('top');
    }
    
    return () => {
      isMountedRef.current = false;
      // Abort any pending /start request so it doesn't race with the next feature
      if (startAbortRef.current) {
        startAbortRef.current.abort();
        startAbortRef.current = null;
      }
      // NOTE: Do NOT send /stop here. Dashboard.jsx handleFeatureClick already
      // awaits the stop before mounting the next feature. Sending another stop
      // from unmount creates a race condition with the next feature's /start.
    };
  }, []);

  const startDetection = async (cameraMode = 'top') => {
    setLoading(true);
    setError(null);
    try {
      setLoadingMessage(`Starting ${cameraMode === 'both' ? 'dual' : cameraMode} camera detection...`);
      
      // Abort any previous pending start request
      if (startAbortRef.current) {
        startAbortRef.current.abort();
      }
      const controller = new AbortController();
      startAbortRef.current = controller;
      const timeout = setTimeout(() => controller.abort(), 15000);
      
      const response = await fetch(`${API_URL}/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera: cameraMode }),
        signal: controller.signal
      });
      clearTimeout(timeout);
      const data = await response.json();
      
      if (!isMountedRef.current) return;
      
      if (data.status === 'success') {
        setViewMode(cameraMode);
        setIsActive(true);
        setLoading(false);
        setLoadingMessage('');
      } else {
        setError(data.message || 'Failed to start detection');
        setLoading(false);
        setLoadingMessage('');
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      setError('Error connecting to server. Please try again.');
      setLoading(false);
      setLoadingMessage('');
    }
  };

  const stopDetection = async () => {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      await fetch(`${API_URL}/stop`, {
        method: 'POST',
        signal: controller.signal,
      });
      clearTimeout(timeout);
    } catch (err) {
      console.warn('Stop request timed out or failed:', err.message);
    }
    setIsActive(false);
    setTopPotholeDetected(false);
    setBottomPotholeDetected(false);
  };

  // Handle view mode change — WebSocket handles streaming automatically
  const handleViewModeChange = async (newMode) => {
    if (newMode === viewMode || !isActive) return;
    if (isSwitchingRef.current) return;
    isSwitchingRef.current = true;
    
    try {
      setTopPotholeDetected(false);
      setBottomPotholeDetected(false);
      
      await startDetection(newMode);
    } finally {
      isSwitchingRef.current = false;
    }
  };

  return (
    <div className="h-full flex flex-col p-4">
      {/* Header with view mode toggle */}
      <div className="flex items-center justify-between mb-4">
        <div className="w-32"></div>
        <h2 className="text-xl font-bold text-white">Pothole Detection</h2>
        
        {/* View Mode Toggle */}
        <div className="flex gap-1 bg-gray-900 rounded-lg p-1">
          <button
            onClick={() => handleViewModeChange('top')}
            className={`px-3 py-1 rounded text-sm transition-all ${
              viewMode === 'top'
                ? 'bg-orange-600 text-white'
                : 'text-gray-400 hover:text-white'
            }`}
            disabled={loading}
          >
            Top
          </button>
          <button
            onClick={() => handleViewModeChange('bottom')}
            className={`px-3 py-1 rounded text-sm transition-all ${
              viewMode === 'bottom'
                ? 'bg-orange-600 text-white'
                : 'text-gray-400 hover:text-white'
            }`}
            disabled={loading}
          >
            Bottom
          </button>
          <button
            onClick={() => handleViewModeChange('both')}
            className={`px-3 py-1 rounded text-sm transition-all ${
              viewMode === 'both'
                ? 'bg-orange-600 text-white'
                : 'text-gray-400 hover:text-white'
            }`}
            disabled={loading}
          >
            Both
          </button>
        </div>
      </div>

      {/* Video Feed Container */}
      <div className="flex-1 flex items-center justify-center gap-4 bg-gray-950 rounded-2xl overflow-hidden relative p-2">
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-gray-950 z-10">
            <div className="animate-spin rounded-full h-12 w-12 border-4 border-orange-500 border-t-transparent mb-4"></div>
            <p className="text-white text-lg">{loadingMessage}</p>
          </div>
        )}

        {error && (
          <div className="flex flex-col items-center justify-center text-center p-8">
            <div className="text-red-500 text-4xl mb-4">⚠️</div>
            <p className="text-white text-lg mb-2">Error</p>
            <p className="text-gray-400 text-sm">{error}</p>
            <button
              onClick={() => startDetection(viewMode)}
              className="mt-4 px-4 py-2 bg-orange-600 hover:bg-orange-500 text-white rounded-lg transition-colors"
            >
              Retry
            </button>
          </div>
        )}

        {!loading && !error && (
          <>
            {/* Top Section - Shows feed when viewMode is 'top' or 'both' */}
            <div className="flex-1 self-stretch relative border-2 border-gray-700 rounded-2xl overflow-hidden">
              <div className="absolute top-2 left-2 bg-gray-950 px-3 py-1 rounded-lg z-10">
                <span className="text-white text-sm font-bold">TOP VIEW</span>
              </div>
              {(viewMode === 'top' || viewMode === 'both') && isActive ? (
                <img
                  ref={topImgRef}
                  alt="Top Camera - Pothole Detection"
                  className="absolute inset-0 m-auto max-w-full max-h-full rounded-2xl"
                  style={{ display: 'block' }}
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center bg-gray-950">
                  <div className="text-center">
                    <div className="text-gray-500 text-4xl mb-2">▲</div>
                    <p className="text-gray-500 text-sm">Switch to Top Camera</p>
                  </div>
                </div>
              )}
              {(viewMode === 'top' || viewMode === 'both') && topPotholeDetected && (
                <div className="absolute top-2 right-2 z-20">
                  <div className="bg-red-600 text-white px-4 py-2 rounded-lg shadow-2xl flex items-center gap-2 animate-pulse">
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <span className="font-bold text-sm">POTHOLE!</span>
                  </div>
                </div>
              )}
            </div>

            {/* Bottom Section - Shows feed when viewMode is 'bottom' or 'both' */}
            <div className="flex-1 self-stretch relative border-2 border-gray-700 rounded-2xl overflow-hidden">
              <div className="absolute top-2 left-2 bg-gray-950 px-3 py-1 rounded-lg z-10">
                <span className="text-white text-sm font-bold">BOTTOM VIEW</span>
              </div>
              {(viewMode === 'bottom' || viewMode === 'both') && isActive ? (
                <img
                  ref={bottomImgRef}
                  alt="Bottom Camera - Pothole Detection"
                  className="absolute inset-0 m-auto max-w-full max-h-full rounded-2xl"
                  style={{ display: 'block' }}
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center bg-gray-950">
                  <div className="text-center">
                    <div className="text-gray-500 text-4xl mb-2">▼</div>
                    <p className="text-gray-500 text-sm">Switch to Bottom Camera</p>
                  </div>
                </div>
              )}
              {(viewMode === 'bottom' || viewMode === 'both') && bottomPotholeDetected && (
                <div className="absolute top-2 right-2 z-20">
                  <div className="bg-red-600 text-white px-4 py-2 rounded-lg shadow-2xl flex items-center gap-2 animate-pulse">
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <span className="font-bold text-sm">POTHOLE!</span>
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Status Bar */}
      <div className="mt-4 flex items-center justify-center gap-4 flex-wrap">
        <div className="flex items-center gap-2 px-4 py-2 bg-gray-900 rounded-lg">
          <div className={`w-2 h-2 rounded-full ${isActive ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`}></div>
          <span className="text-sm text-gray-300">
            {isActive ? `Detection Active (${viewMode === 'both' ? 'Dual' : viewMode === 'top' ? 'Top' : 'Bottom'})` : 'Detection Inactive'}
          </span>
        </div>
        {isActive && (
          <div className="px-4 py-2 bg-gray-900 rounded-lg">
            <span className="text-sm text-gray-300">Real-time Analysis</span>
          </div>
        )}
        {(topPotholeDetected || bottomPotholeDetected) && (
          <div className="px-4 py-2 bg-red-900/50 rounded-lg border border-red-500">
            <span className="text-sm text-red-300 font-semibold">
              ⚠️ {topPotholeDetected && bottomPotholeDetected ? 'Both Detected' : topPotholeDetected ? 'Top Alert' : 'Bottom Alert'}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};

export default PotholeDetector;
