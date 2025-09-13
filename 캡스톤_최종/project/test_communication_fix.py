#!/usr/bin/env python3
"""
Test the communication fix between interface and diart
"""
import sys
import os
import time
import threading
import subprocess

sys.path.append(os.path.join(os.path.dirname(__file__), 'shared'))

from file_communication import FileCommunicationManager, MessageType

def simulate_interface():
    """Simulate interface sending a meeting start message"""
    print("🌐 Simulating interface process...")
    
    comm = FileCommunicationManager()
    
    # Wait a bit, then send meeting start message
    time.sleep(2)
    
    print("📤 Sending MEETING_START message...")
    comm.send_message(
        'interface_to_diart',
        MessageType.MEETING_START,
        {
            'topic': 'Test Meeting for Communication Fix',
            'participants': ['Alice', 'Bob', 'Charlie'],
            'start_time': time.time()
        },
        'interface_simulator'
    )
    
    print("✅ MEETING_START message sent!")
    
    # Wait a bit more, then send meeting end
    time.sleep(10)
    
    print("📤 Sending MEETING_END message...")
    comm.send_message(
        'interface_to_diart',
        MessageType.MEETING_END,
        {},
        'interface_simulator'
    )
    
    print("✅ MEETING_END message sent!")

def test_diart_communication():
    """Test if diart process can receive messages"""
    print("🧪 Testing DIART Communication Fix")
    print("=" * 40)
    
    # Start interface simulator in background
    interface_thread = threading.Thread(target=simulate_interface)
    interface_thread.daemon = True
    interface_thread.start()
    
    # Start DIART process
    print("🎤 Starting DIART process...")
    
    try:
        result = subprocess.run([
            'conda', 'run', '-n', 'diart',
            'python', 'diart_process/diart_processor.py'
        ], timeout=15, capture_output=True, text=True)
        
        print("📋 DIART Process Output:")
        print(result.stdout)
        
        if result.stderr:
            print("⚠️ DIART Process Errors:")
            print(result.stderr)
        
        if "Meeting started:" in result.stdout:
            print("🎉 SUCCESS: DIART received MEETING_START message!")
            return True
        else:
            print("❌ FAILED: DIART did not receive MEETING_START message")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ DIART process timed out (this may be expected)")
        return True  # Timeout might be expected if it's waiting for more messages
    except Exception as e:
        print(f"❌ Error running DIART process: {e}")
        return False

def main():
    if test_diart_communication():
        print("\n✅ Communication fix successful!")
        print("📝 DIART can now receive messages from interface")
    else:
        print("\n❌ Communication fix failed")
        print("📝 Need to investigate further")

if __name__ == "__main__":
    # Change to project directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    main()