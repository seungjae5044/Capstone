
import sys
import os
sys.path.append("shared")

from flask import Flask
from flask_socketio import SocketIO

app = Flask(__name__)
app.config["SECRET_KEY"] = "test"
socketio = SocketIO(app, async_mode="gevent")

@app.route("/")
def index():
    return "<h1>Meeting Evaluation System</h1><p>Test Page Working!</p>"

if __name__ == "__main__":
    print("Starting test server on http://localhost:5001")
    socketio.run(app, host="127.0.0.1", port=5001, debug=False)
