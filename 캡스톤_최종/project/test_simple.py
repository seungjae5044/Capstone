#!/usr/bin/env python3
"""
Simple test script to verify basic functionality
"""
import sys
import os
import time
import threading
import subprocess

def test_communication():
    """Test basic communication module"""
    try:
        sys.path.append('shared')
        from communication import CommunicationManager, MessageType
        
        comm = CommunicationManager()
        print("✅ Communication module loaded successfully")
        
        # Test message sending/receiving
        comm.send_message('diart_to_llm', MessageType.TRANSCRIPTION, 
                         {'text': 'test', 'speaker_id': 'speaker_0'}, 'test')
        
        msg = comm.receive_message('diart_to_llm')
        if msg and msg.data['text'] == 'test':
            print("✅ Message passing works")
        else:
            print("❌ Message passing failed")
            
        return True
        
    except Exception as e:
        print(f"❌ Communication test failed: {e}")
        return False

def test_llm_evaluator():
    """Test LLM evaluator with mock mode"""
    try:
        sys.path.append('shared')
        sys.path.append('llm_process')
        
        from communication import CommunicationManager, MessageType
        from llm_evaluator import LLMEvaluator
        
        comm = CommunicationManager()
        evaluator = LLMEvaluator(comm)
        evaluator.meeting_topic = "AI development discussion"
        
        # Test mock evaluation
        topic_score = evaluator.evaluate_topic_relevance("Let's discuss machine learning algorithms")
        novelty_score = evaluator.evaluate_novelty("This is a new idea about neural networks")
        
        print(f"✅ LLM Evaluator test: Topic={topic_score}, Novelty={novelty_score}")
        return True
        
    except Exception as e:
        print(f"❌ LLM Evaluator test failed: {e}")
        return False

def test_flask_app():
    """Test Flask app startup"""
    try:
        # Start Flask app in background
        env = os.environ.copy()
        env['PYTHONPATH'] = os.getcwd()
        
        proc = subprocess.Popen([
            'conda', 'run', '-n', 'interface', 
            'python', 'interface_process/app.py'
        ], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        time.sleep(3)  # Wait for startup
        
        if proc.poll() is None:
            print("✅ Flask app started successfully")
            proc.terminate()
            proc.wait()
            return True
        else:
            stdout, stderr = proc.communicate()
            print(f"❌ Flask app failed to start")
            print(f"Error: {stderr.decode()}")
            return False
            
    except Exception as e:
        print(f"❌ Flask app test failed: {e}")
        return False

def test_dependencies():
    """Test environment dependencies"""
    tests = [
        ('diart', 'import diart; print("diart OK")'),
        ('llm', 'import torch; print("torch OK")'),
        ('interface', 'import flask, flask_socketio; print("flask OK")')
    ]
    
    all_passed = True
    for env, cmd in tests:
        try:
            result = subprocess.run([
                'conda', 'run', '-n', env, 'python', '-c', cmd
            ], capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0:
                print(f"✅ {env} environment OK")
            else:
                print(f"❌ {env} environment failed: {result.stderr}")
                all_passed = False
                
        except Exception as e:
            print(f"❌ {env} environment test failed: {e}")
            all_passed = False
    
    return all_passed

def main():
    print("🧪 Running Basic System Tests")
    print("=" * 40)
    
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Communication", test_communication),
        ("LLM Evaluator", test_llm_evaluator),
        ("Flask App", test_flask_app)
    ]
    
    passed = 0
    total = len(tests)
    
    for name, test_func in tests:
        print(f"\n🔍 Testing {name}...")
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {name} test crashed: {e}")
    
    print(f"\n📊 Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! System ready for use.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")

if __name__ == "__main__":
    main()