from app import create_app, socketio

app = create_app()

if __name__ == '__main__':
    # Use SocketIO run for WebSocket support (real-time frame/status push).
    # async_mode='threading' — compatible with existing threading.Thread workers.
    # allow_unsafe_werkzeug=True required for Werkzeug dev server with SocketIO.
    # For production: gunicorn -w 1 -k eventlet run:app
    socketio.run(
        app,
        debug=True,
        host='0.0.0.0',
        port=5000,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )
