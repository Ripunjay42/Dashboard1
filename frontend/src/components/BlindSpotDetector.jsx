import React, { useState, useEffect, useRef, useCallback } from 'react';
import { useSocketFrame, useSocketStatus } from '../hooks/useSocket';

const BlindSpotDetector = ({ onBack }) => {
  const [isActive, setIsActive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMessage, setLoadingMessage] = useState('Initializing cameras...');
  const [error, setError] = useState(null);
  const [leftDanger, setLeftDanger] = useState(false);
  const [rightDanger, setRightDanger] = useState(false);
  const [viewMode, setViewMode] = useState('left'); // 'left', 'right', or 'both'
  const leftImgRef = useRef(null);
  const rightImgRef = useRef(null);
  const API_URL = 'http://localhost:5000/api/blindspot';
  const hasStartedRef = useRef(false);
  const isMountedRef = useRef(true);
  const isSwitchingRef = useRef(false);
  const startAbortRef = useRef(null);  // AbortController for pending /start fetch

  // ─── WebSocket frame streams ───
  const leftWsActive = isActive && (viewMode === 'left' || viewMode === 'both');
  const rightWsActive = isActive && (viewMode === 'right' || viewMode === 'both');
  useSocketFrame('blindspot_left_frame', leftImgRef, leftWsActive);
  useSocketFrame('blindspot_right_frame', rightImgRef, rightWsActive);

  // ─── WebSocket status stream ───
  const handleStatus = useCallback((data) => {
    if (data.left_danger !== undefined) setLeftDanger(data.left_danger);
    if (data.right_danger !== undefined) setRightDanger(data.right_danger);
  }, []);
  useSocketStatus('blindspot_status', handleStatus, isActive);

  useEffect(() => {
    isMountedRef.current = true;
    
    if (!hasStartedRef.current) {
      hasStartedRef.current = true;
      startDetection();
    }
    
    return () => {
      isMountedRef.current = false;
      // Abort any pending /start request so it doesn't race with the next feature
      if (startAbortRef.current) {
        startAbortRef.current.abort();
        startAbortRef.current = null;
      }
      // NOTE: Do NOT send /stop here — the Dashboard's handleFeatureClick already
      // awaits stopActiveFeature() before switching. Sending another stop from
      // unmount creates a race condition (3x concurrent stop + start = 500 errors).
    };
  }, []);

  const startDetection = async (cameraMode = 'left') => {
    setLoading(true);
    setError(null);
    try {
      setLoadingMessage('Starting blind spot detection...');
      
      // Abort any previous pending start request
      if (startAbortRef.current) {
        startAbortRef.current.abort();
      }
      // 15s timeout: self-healing cleanup (~1s) + camera open (up to 10s)
      const controller = new AbortController();
      startAbortRef.current = controller;
      const timeout = setTimeout(() => controller.abort(), 15000);
      
      // Pass camera mode to backend
      const response = await fetch(`${API_URL}/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera: cameraMode }),
        signal: controller.signal
      });
      clearTimeout(timeout);
      const data = await response.json();
      
      if (data.status === 'success') {
        if (!isMountedRef.current) return;
        
        setIsActive(true);
        setLoading(false);
        setLoadingMessage('');
      } else {
        if (!isMountedRef.current) return;
        setError(data.message || 'Failed to start detection');
        setLoading(false);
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
      console.warn('Stop request failed/timed out:', err.message);
    }
    
    setIsActive(false);
    setLeftDanger(false);
    setRightDanger(false);
  };

  // Handle view mode change — WebSocket handles streaming automatically
  const handleViewModeChange = async (newMode) => {
    if (newMode === viewMode) return;
    if (isSwitchingRef.current) return;
    isSwitchingRef.current = true;
    
    try {
      setViewMode(newMode);
      setLeftDanger(false);
      setRightDanger(false);
      
      await startDetection(newMode);
    } finally {
      isSwitchingRef.current = false;
    }
  };

  return (
    <div className="h-full flex flex-col p-4">
      {/* Header with View Mode Toggle */}
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-xl font-bold text-white">Blind Spot Detection</h2>
        
        {/* View Mode Toggle - Left, Both, or Right */}
        <div className="flex items-center gap-1 bg-gray-800 rounded-lg p-1">
          <button
            onClick={() => handleViewModeChange('left')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
              viewMode === 'left'
                ? 'bg-purple-600 text-white shadow-lg'
                : 'text-gray-400 hover:text-white hover:bg-gray-700'
            }`}
          >
            Left
          </button>
          <button
            onClick={() => handleViewModeChange('both')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
              viewMode === 'both'
                ? 'bg-purple-600 text-white shadow-lg'
                : 'text-gray-400 hover:text-white hover:bg-gray-700'
            }`}
          >
            Both
          </button>
          <button
            onClick={() => handleViewModeChange('right')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
              viewMode === 'right'
                ? 'bg-purple-600 text-white shadow-lg'
                : 'text-gray-400 hover:text-white hover:bg-gray-700'
            }`}
          >
            Right
          </button>
        </div>
      </div>

      {/* Video Feed Container */}
      <div className="flex-1 flex gap-2 bg-gray-950 rounded-2xl overflow-hidden relative">
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-gray-950 z-10">
            <div className="animate-spin rounded-full h-12 w-12 border-4 border-cyan-500 border-t-transparent mb-4"></div>
            <p className="text-white text-lg">{loadingMessage}</p>
          </div>
        )}

        {error && (
          <div className="flex flex-col items-center justify-center text-center p-8 w-full">
            <div className="text-red-500 text-4xl mb-4">⚠️</div>
            <p className="text-white text-lg mb-2">Error</p>
            <p className="text-gray-400 text-sm">{error}</p>
            <button
              onClick={startDetection}
              className="mt-4 px-4 py-2 bg-cyan-600 hover:bg-cyan-500 text-white rounded-lg transition-colors"
            >
              Retry
            </button>
          </div>
        )}

        {!loading && !error && (
          <>
            {/* Left Section - Shows feed when viewMode is 'left' or 'both' */}
            <div className="flex-1 relative border-2 border-gray-700 rounded-2xl overflow-hidden">
              <div className="absolute top-2 left-2 bg-gray-950 px-3 py-1 rounded-lg z-10">
                <span className="text-white text-sm font-bold">LEFT MIRROR</span>
              </div>
              {(viewMode === 'left' || viewMode === 'both') && isActive ? (
                <img
                  ref={leftImgRef}
                  alt="Left Blind Spot Feed"
                  className="absolute inset-0 m-auto max-w-full max-h-full rounded-2xl"
                  style={{ display: 'block' }}
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center bg-gray-950">
                  <div className="text-center">
                    <div className="text-gray-500 text-4xl mb-2">◀</div>
                    <p className="text-gray-500 text-sm">Switch to Left Camera</p>
                  </div>
                </div>
              )}
              {(viewMode === 'left' || viewMode === 'both') && leftDanger && (
                <div className="absolute top-2 right-2 z-20">
                  <div className="bg-red-600 text-white px-4 py-2 rounded-lg shadow-2xl flex items-center gap-2 animate-pulse">
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <span className="font-bold text-sm">DANGER!</span>
                  </div>
                </div>
              )}
            </div>

            {/* Right Section - Shows feed when viewMode is 'right' or 'both' */}
            <div className="flex-1 relative border-2 border-gray-700 rounded-2xl overflow-hidden">
              <div className="absolute top-2 left-2 bg-gray-950 px-3 py-1 rounded-lg z-10">
                <span className="text-white text-sm font-bold">RIGHT MIRROR</span>
              </div>
              {(viewMode === 'right' || viewMode === 'both') && isActive ? (
                <img
                  ref={rightImgRef}
                  alt="Right Blind Spot Feed"
                  className="absolute inset-0 m-auto max-w-full max-h-full rounded-2xl"
                  style={{ display: 'block' }}
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center bg-gray-950">
                  <div className="text-center">
                    <div className="text-gray-500 text-4xl mb-2">▶</div>
                    <p className="text-gray-500 text-sm">Switch to Right Camera</p>
                  </div>
                </div>
              )}
              {(viewMode === 'right' || viewMode === 'both') && rightDanger && (
                <div className="absolute top-2 right-2 z-20">
                  <div className="bg-red-600 text-white px-4 py-2 rounded-lg shadow-2xl flex items-center gap-2 animate-pulse">
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <span className="font-bold text-sm">DANGER!</span>
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Status Bar */}
      <div className="mt-3 flex items-center justify-center gap-3 flex-wrap">
        <div className="flex items-center gap-2 px-3 py-1.5 bg-gray-900 rounded-lg">
          <div className={`w-2 h-2 rounded-full ${isActive ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`}></div>
          <span className="text-xs text-gray-300">
            {isActive ? 'Detection Active' : 'Detection Inactive'}
          </span>
        </div>
        {isActive && (
          <div className="px-3 py-1.5 bg-gray-900 rounded-lg">
            <span className="text-xs text-gray-300">
              {viewMode === 'both' ? 'Both Cameras Active' : viewMode === 'left' ? 'Left Camera Active' : 'Right Camera Active'}
            </span>
          </div>
        )}
        {/* Show danger warning for active camera(s) */}
        {((viewMode === 'left' || viewMode === 'both') && leftDanger) && (
          <div className="px-3 py-1.5 bg-red-900/50 rounded-lg border border-red-500">
            <span className="text-xs text-red-300 font-semibold">⚠️ Left Side Warning</span>
          </div>
        )}
        {((viewMode === 'right' || viewMode === 'both') && rightDanger) && (
          <div className="px-3 py-1.5 bg-red-900/50 rounded-lg border border-red-500">
            <span className="text-xs text-red-300 font-semibold">⚠️ Right Side Warning</span>
          </div>
        )}
      </div>
    </div>
  );
};

export default BlindSpotDetector;
