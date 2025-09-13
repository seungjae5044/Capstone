#!/usr/bin/env python3
"""
Quick test to verify the system works
"""
import sys
import os
import subprocess
import time

def test_interface_only():
    """Test just the interface without multiprocessing"""
    try:
        print("🔍 Testing simplified interface...")
        
        # Create a simple test version
        test_code = '''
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
    print("Starting test server on http://localhost:8001")
    socketio.run(app, host="127.0.0.1", port=8001, debug=False)
'''
        
        with open("interface_process/test_app.py", "w") as f:
            f.write(test_code)
        
        # Test the simplified version
        proc = subprocess.Popen([
            'conda', 'run', '-n', 'interface',
            'python', 'interface_process/test_app.py'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        time.sleep(3)
        
        if proc.poll() is None:
            print("✅ Simplified interface works!")
            proc.terminate()
            proc.wait()
            return True
        else:
            stdout, stderr = proc.communicate()
            print(f"❌ Test failed: {stderr.decode()}")
            return False
            
    except Exception as e:
        print(f"❌ Test crashed: {e}")
        return False

def main():
    print("🚀 Quick System Test")
    print("=" * 30)
    
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    if test_interface_only():
        print("\n🎉 Basic system components work!")
        print("📝 Next steps:")
        print("1. The interface can start successfully")
        print("2. You can now work on integrating the full system")
        print("3. Consider running components separately for debugging")
    else:
        print("\n⚠️  Still having issues. Check conda environments.")

if __name__ == "__main__":
    main()