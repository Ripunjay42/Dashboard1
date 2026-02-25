import { useEffect, useRef, useState, useCallback } from 'react';
import { io } from 'socket.io-client';

const SOCKET_URL = 'http://localhost:5000';

// Singleton socket instance shared across all components
let _socket = null;
let _refCount = 0;
let _disconnectTimer = null;

function getSocket() {
  // Cancel any pending delayed disconnect — socket stays alive during fast switches
  if (_disconnectTimer) {
    clearTimeout(_disconnectTimer);
    _disconnectTimer = null;
  }
  if (!_socket) {
    _socket = io(SOCKET_URL, {
      transports: ['websocket'],
      reconnection: true,
      reconnectionAttempts: Infinity,
      reconnectionDelay: 500,
      reconnectionDelayMax: 3000,
      timeout: 10000,
    });
  }
  _refCount++;
  return _socket;
}

function releaseSocket() {
  _refCount--;
  if (_refCount <= 0) {
    _refCount = 0;
    // Delay disconnect by 2s so fast feature switches reuse the same socket
    // instead of disconnect → reconnect (which adds ~500ms latency)
    if (!_disconnectTimer) {
      _disconnectTimer = setTimeout(() => {
        _disconnectTimer = null;
        if (_refCount <= 0 && _socket) {
          _socket.disconnect();
          _socket = null;
        }
      }, 2000);
    }
  }
}

/**
 * Hook to subscribe to a binary frame event over SocketIO.
 * Converts raw JPEG bytes → Blob URL and assigns to the provided imgRef.
 *
 * @param {string} eventName  - SocketIO event name (e.g. 'pothole_top_frame')
 * @param {React.RefObject} imgRef - Ref to an <img> element
 * @param {boolean} active    - Whether to listen (toggle on/off)
 */
export function useSocketFrame(eventName, imgRef, active) {
  const blobUrlRef = useRef(null);
  const socketRef = useRef(null);

  useEffect(() => {
    if (!active) return;
    const socket = getSocket();
    socketRef.current = socket;

    const handler = (data) => {
      // data arrives as ArrayBuffer or Blob from SocketIO binary transport
      const blob = data instanceof Blob ? data : new Blob([data], { type: 'image/jpeg' });
      if (blobUrlRef.current) URL.revokeObjectURL(blobUrlRef.current);
      const url = URL.createObjectURL(blob);
      blobUrlRef.current = url;
      if (imgRef.current) imgRef.current.src = url;
    };

    socket.on(eventName, handler);

    return () => {
      socket.off(eventName, handler);
      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
        blobUrlRef.current = null;
      }
      releaseSocket();
    };
  }, [eventName, active]);
}

/**
 * Hook to subscribe to a JSON status event over SocketIO.
 *
 * @param {string} eventName  - SocketIO event name (e.g. 'pothole_status')
 * @param {function} onStatus - Callback receiving the parsed status object
 * @param {boolean} active    - Whether to listen (toggle on/off)
 */
export function useSocketStatus(eventName, onStatus, active) {
  const socketRef = useRef(null);

  useEffect(() => {
    if (!active) return;
    const socket = getSocket();
    socketRef.current = socket;

    socket.on(eventName, onStatus);

    return () => {
      socket.off(eventName, onStatus);
      releaseSocket();
    };
  }, [eventName, active]);
}

/**
 * Hook providing raw socket connected state (for debugging / status bar).
 */
export function useSocketConnected() {
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const socket = getSocket();
    const onConnect = () => setConnected(true);
    const onDisconnect = () => setConnected(false);

    if (socket.connected) setConnected(true);
    socket.on('connect', onConnect);
    socket.on('disconnect', onDisconnect);

    return () => {
      socket.off('connect', onConnect);
      socket.off('disconnect', onDisconnect);
      releaseSocket();
    };
  }, []);

  return connected;
}
