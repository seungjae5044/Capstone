#!/usr/bin/env python3
"""
Test script for Redis-based communication system
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'shared'))

import time
import threading
from redis_communication import RedisCommunicationManager, MessageType

def test_redis_connection():
    """Test basic Redis connection"""
    print("Testing Redis connection...")
    comm_manager = RedisCommunicationManager()
    
    if comm_manager.ping():
        print("✓ Redis connection successful")
        return True
    else:
        print("✗ Redis connection failed")
        return False

def test_message_sending():
    """Test message sending and receiving"""
    print("\nTesting message sending and receiving...")
    comm_manager = RedisCommunicationManager()
    
    # Clear queues first
    comm_manager.clear_queue('transcription')
    comm_manager.clear_queue('evaluation')
    comm_manager.clear_queue('control')
    
    # Test 1: Send to transcription queue
    comm_manager.send_message(
        'transcription',
        MessageType.TRANSCRIPTION,
        {'text': 'Hello world', 'speaker_id': 'speaker_0'},
        'test_sender'
    )
    
    # Test 2: Send to control queue
    comm_manager.send_message(
        'control',
        MessageType.START,
        {'topic': 'Test meeting'},
        'test_sender'
    )
    
    # Test 3: Receive messages
    msg1 = comm_manager.receive_message('transcription', timeout=1)
    msg2 = comm_manager.receive_message('control', timeout=1)
    
    if msg1 and msg1.type == MessageType.TRANSCRIPTION:
        print("✓ Transcription message sent and received successfully")
        print(f"  Content: {msg1.data}")
    else:
        print("✗ Transcription message test failed")
        return False
        
    if msg2 and msg2.type == MessageType.START:
        print("✓ Control message sent and received successfully")
        print(f"  Content: {msg2.data}")
    else:
        print("✗ Control message test failed")
        return False
    
    return True

def test_queue_operations():
    """Test queue operations like length, clearing"""
    print("\nTesting queue operations...")
    comm_manager = RedisCommunicationManager()
    
    # Clear queue
    comm_manager.clear_queue('evaluation')
    
    # Check empty queue
    length = comm_manager.get_queue_length('evaluation')
    if length == 0:
        print("✓ Queue clearing works")
    else:
        print(f"✗ Queue not properly cleared, length: {length}")
        return False
    
    # Add messages
    for i in range(3):
        comm_manager.send_message(
            'evaluation',
            MessageType.EVALUATION,
            {'score': i},
            'test_sender'
        )
    
    # Check queue length
    length = comm_manager.get_queue_length('evaluation')
    if length == 3:
        print("✓ Queue length tracking works")
    else:
        print(f"✗ Queue length incorrect, expected 3, got {length}")
        return False
    
    # Clear and check again
    comm_manager.clear_queue('evaluation')
    length = comm_manager.get_queue_length('evaluation')
    if length == 0:
        print("✓ Queue clearing after messages works")
    else:
        print(f"✗ Queue not cleared after messages, length: {length}")
        return False
    
    return True

def test_multi_process_simulation():
    """Simulate multi-process communication"""
    print("\nTesting multi-process simulation...")
    comm_manager = RedisCommunicationManager()
    
    # Clear queues
    comm_manager.clear_queue('transcription')
    comm_manager.clear_queue('evaluation')
    comm_manager.clear_queue('control')
    
    results = {'diart_received': False, 'llm_received': False, 'interface_received': False}
    
    def mock_diart_process():
        """Mock diart process"""
        # Wait for start signal
        while True:
            msg = comm_manager.receive_message('control', timeout=1)
            if msg and msg.type == MessageType.START:
                print("  Diart: Received start signal")
                results['diart_received'] = True
                break
        
        # Send transcription
        time.sleep(0.1)
        comm_manager.send_message(
            'transcription',
            MessageType.TRANSCRIPTION,
            {'text': 'Mock transcription', 'speaker_id': 'speaker_0'},
            'diart'
        )
        print("  Diart: Sent transcription")
    
    def mock_llm_process():
        """Mock LLM process"""
        # Wait for transcription
        while True:
            msg = comm_manager.receive_message('transcription', timeout=2)
            if msg and msg.type == MessageType.TRANSCRIPTION:
                print("  LLM: Received transcription")
                results['llm_received'] = True
                break
        
        # Send evaluation
        time.sleep(0.1)
        comm_manager.send_message(
            'evaluation',
            MessageType.EVALUATION,
            {'topic_score': 8, 'novelty_score': 7},
            'llm'
        )
        print("  LLM: Sent evaluation")
    
    def mock_interface_process():
        """Mock interface process"""
        # Wait for evaluation
        while True:
            msg = comm_manager.receive_message('evaluation', timeout=3)
            if msg and msg.type == MessageType.EVALUATION:
                print("  Interface: Received evaluation")
                results['interface_received'] = True
                break
    
    # Start processes
    diart_thread = threading.Thread(target=mock_diart_process)
    llm_thread = threading.Thread(target=mock_llm_process)
    interface_thread = threading.Thread(target=mock_interface_process)
    
    diart_thread.start()
    llm_thread.start()
    interface_thread.start()
    
    # Send start signal
    time.sleep(0.1)
    comm_manager.send_message(
        'control',
        MessageType.START,
        {'topic': 'Test meeting'},
        'interface'
    )
    print("  Interface: Sent start signal")
    
    # Wait for all threads
    diart_thread.join(timeout=5)
    llm_thread.join(timeout=5)
    interface_thread.join(timeout=5)
    
    # Check results
    if all(results.values()):
        print("✓ Multi-process simulation successful")
        return True
    else:
        print(f"✗ Multi-process simulation failed: {results}")
        return False

def main():
    """Run all tests"""
    print("=== Redis Communication System Tests ===\n")
    
    tests = [
        test_redis_connection,
        test_message_sending,
        test_queue_operations,
        test_multi_process_simulation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with error: {e}")
    
    print(f"\n=== Test Results ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Redis communication system is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check Redis server and configuration.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)