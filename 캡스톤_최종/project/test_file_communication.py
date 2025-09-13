#!/usr/bin/env python3
"""
Test file-based communication system
"""
import sys
import os
import time
import threading

sys.path.append(os.path.join(os.path.dirname(__file__), 'shared'))

from file_communication import FileCommunicationManager, MessageType

def test_send_receive():
    """Test basic send/receive functionality"""
    print("🧪 Testing file-based communication...")
    
    # Create two communication managers (simulating different processes)
    sender = FileCommunicationManager()
    receiver = FileCommunicationManager()
    
    # Send a message
    sender.send_message(
        'interface_to_diart',
        MessageType.MEETING_START,
        {'topic': 'Test Meeting', 'participants': ['Alice', 'Bob']},
        'test_sender'
    )
    
    print("✅ Message sent")
    
    # Receive the message
    msg = receiver.receive_message('interface_to_diart', timeout=2.0)
    
    if msg:
        print(f"✅ Message received: {msg.type.value}")
        print(f"   Data: {msg.data}")
        print(f"   Sender: {msg.sender}")
        return True
    else:
        print("❌ No message received")
        return False

def test_timeout():
    """Test timeout functionality"""
    print("\n🧪 Testing timeout...")
    
    receiver = FileCommunicationManager()
    
    # Try to receive from empty channel with timeout
    start_time = time.time()
    msg = receiver.receive_message('interface_to_diart', timeout=1.0)
    elapsed = time.time() - start_time
    
    if msg is None and 0.9 <= elapsed <= 1.5:
        print(f"✅ Timeout works correctly ({elapsed:.2f}s)")
        return True
    else:
        print(f"❌ Timeout failed ({elapsed:.2f}s)")
        return False

def test_multiple_messages():
    """Test multiple message handling"""
    print("\n🧪 Testing multiple messages...")
    
    sender = FileCommunicationManager()
    receiver = FileCommunicationManager()
    
    # Send multiple messages
    for i in range(3):
        sender.send_message(
            'diart_to_llm',
            MessageType.TRANSCRIPTION,
            {'text': f'Message {i}', 'speaker_id': f'speaker_{i}'},
            'test_sender'
        )
    
    # Receive messages
    received = []
    for i in range(3):
        msg = receiver.receive_message('diart_to_llm', timeout=1.0)
        if msg:
            received.append(msg.data['text'])
    
    if len(received) == 3:
        print(f"✅ Received all messages: {received}")
        return True
    else:
        print(f"❌ Only received {len(received)} messages: {received}")
        return False

def test_channel_status():
    """Test channel status functionality"""
    print("\n🧪 Testing channel status...")
    
    comm = FileCommunicationManager()
    
    # Clear all channels
    for channel in ['interface_to_diart', 'diart_to_llm', 'llm_to_interface', 'interface_to_llm']:
        comm.clear_channel(channel)
    
    # Send some messages
    comm.send_message('interface_to_diart', MessageType.MEETING_START, {}, 'test')
    comm.send_message('diart_to_llm', MessageType.TRANSCRIPTION, {}, 'test')
    
    status = comm.get_channel_status()
    print(f"Channel status: {status}")
    
    if status['interface_to_diart'] >= 1 and status['diart_to_llm'] >= 1:
        print("✅ Channel status works")
        return True
    else:
        print("❌ Channel status failed")
        return False

def main():
    print("🧪 File Communication System Test")
    print("=" * 40)
    
    tests = [
        ("Basic Send/Receive", test_send_receive),
        ("Timeout", test_timeout),
        ("Multiple Messages", test_multiple_messages),
        ("Channel Status", test_channel_status)
    ]
    
    passed = 0
    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {name} crashed: {e}")
    
    print(f"\n📊 Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 File communication system works!")
        print("📁 Communication files located in:", FileCommunicationManager().base_dir)
    else:
        print("⚠️  Some tests failed")

if __name__ == "__main__":
    main()