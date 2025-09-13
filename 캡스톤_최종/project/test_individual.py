#!/usr/bin/env python3
"""
각 프로세스 개별 실행 테스트
"""
import subprocess
import time
import os
import signal
import sys

class ProcessTester:
    def __init__(self):
        self.processes = []
        
    def test_llm_process(self):
        """LLM 프로세스만 테스트"""
        print("🧠 Testing LLM Process...")
        
        try:
            proc = subprocess.Popen([
                '/bin/bash', 'start_llm.sh'
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
            text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
            
            # 3초 대기 후 상태 확인
            time.sleep(3)
            
            if proc.poll() is None:
                print("✅ LLM process started successfully")
                proc.terminate()
                proc.wait()
                return True
            else:
                stdout, stderr = proc.communicate()
                print(f"❌ LLM process failed:")
                print(f"STDOUT: {stdout}")
                print(f"STDERR: {stderr}")
                return False
                
        except Exception as e:
            print(f"❌ LLM test crashed: {e}")
            return False
    
    def test_interface_process(self):
        """인터페이스 프로세스만 테스트"""
        print("🌐 Testing Interface Process...")
        
        try:
            proc = subprocess.Popen([
                '/bin/bash', 'start_interface.sh'
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
            
            # 5초 대기 후 상태 확인
            time.sleep(5)
            
            if proc.poll() is None:
                print("✅ Interface process started successfully")
                print("🌐 Should be available at http://localhost:5000")
                proc.terminate()
                proc.wait()
                return True
            else:
                stdout, stderr = proc.communicate()
                print(f"❌ Interface process failed:")
                print(f"STDOUT: {stdout}")
                print(f"STDERR: {stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Interface test crashed: {e}")
            return False
    
    def test_communication_only(self):
        """통신 모듈만 테스트"""
        print("📡 Testing Communication Module...")
        
        try:
            test_code = '''
import sys
import os
sys.path.append("shared")

from communication import CommunicationManager, MessageType

# 통신 관리자 생성
comm = CommunicationManager()
print("✅ Communication manager created")

# 메시지 보내기
comm.send_message(
    "diart_to_llm", 
    MessageType.TRANSCRIPTION,
    {"text": "테스트 메시지", "speaker_id": "speaker_0"},
    "test"
)
print("✅ Message sent")

# 메시지 받기
msg = comm.receive_message("diart_to_llm")
if msg and msg.data["text"] == "테스트 메시지":
    print("✅ Message received correctly")
else:
    print("❌ Message receiving failed")

print("✅ Communication test completed")
'''
            
            result = subprocess.run([
                'python', '-c', test_code
            ], capture_output=True, text=True, 
            cwd=os.path.dirname(os.path.abspath(__file__)))
            
            if result.returncode == 0:
                print("✅ Communication module works")
                print(result.stdout)
                return True
            else:
                print(f"❌ Communication test failed: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Communication test crashed: {e}")
            return False
    
    def run_all_tests(self):
        """모든 개별 테스트 실행"""
        print("🧪 Individual Process Testing")
        print("=" * 40)
        
        tests = [
            ("Communication Module", self.test_communication_only),
            ("LLM Process", self.test_llm_process),
            ("Interface Process", self.test_interface_process)
        ]
        
        passed = 0
        total = len(tests)
        
        for name, test_func in tests:
            print(f"\n🔍 Testing {name}...")
            try:
                if test_func():
                    passed += 1
                    print(f"✅ {name} passed")
                else:
                    print(f"❌ {name} failed")
            except Exception as e:
                print(f"💥 {name} crashed: {e}")
        
        print(f"\n📊 Results: {passed}/{total} tests passed")
        
        if passed == total:
            print("\n🎉 All individual components work!")
            print("📝 You can now run processes separately:")
            print("   Terminal 1: ./start_llm.sh")
            print("   Terminal 2: ./start_diart.sh") 
            print("   Terminal 3: ./start_interface.sh")
        else:
            print("\n⚠️  Some components need fixing")

def main():
    # Change to project directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    tester = ProcessTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()