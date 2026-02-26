from app import create_app, socketio

app = create_app()

if __name__ == '__main__':
    # Use SocketIO run for WebSocket support (real-time frame/status push).
    # async_mode='threading' — compatible with existing threading.Thread workers.
    # allow_unsafe_werkzeug=True required for Werkzeug dev server with SocketIO.
    # debug=False: CRITICAL — debug=True triggers werkzeug's interactive debugger,
    # which interferes with Flask-SocketIO's WSGI response handling and causes
    # "write() before start_response" assertion errors on /start endpoints.
    # For production: gunicorn -w 1 -k eventlet run:app
    socketio.run(
        app,
        debug=False,
        host='0.0.0.0',
        port=5000,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )
