#!/usr/bin/env python3
"""
통합 시스템 시작 스크립트 - 단순화된 버전
"""

import subprocess
import sys
import time
import signal
import os
from pathlib import Path

def run_command(command, name):
    """명령어 실행"""
    print(f"🚀 {name} 시작 중...")
    try:
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return process
    except Exception as e:
        print(f"❌ {name} 시작 실패: {e}")
        return None

def main():
    """메인 실행 함수"""
    print("🎯 실시간 회의 평가 시스템 시작")
    print("=" * 50)
    
    # 프로젝트 디렉토리 확인
    project_dir = Path(__file__).parent
    if not project_dir.exists():
        print("❌ project 디렉토리를 찾을 수 없습니다.")
        return
    
    processes = []
    
    try:
        # 1. API 서버 시작
        print("\n1️⃣ API 서버 시작...")
        api_process = run_command("python api_server.py", "API 서버")
        if api_process:
            processes.append(("API 서버", api_process))
        time.sleep(2)  # API 서버 시작 대기
        
        # 2. 웹 인터페이스 시작
        print("\n2️⃣ 웹 인터페이스 시작...")
        web_process = run_command("python web_interface.py", "웹 인터페이스")
        if web_process:
            processes.append(("웹 인터페이스", web_process))
        time.sleep(2)  # 웹 인터페이스 시작 대기
        
        # 3. LLM 평가기 시작
        print("\n3️⃣ LLM 평가기 시작...")
        llm_process = run_command("python llm_evaluator.py", "LLM 평가기")
        if llm_process:
            processes.append(("LLM 평가기", llm_process))
        time.sleep(2)  # LLM 평가기 시작 대기
        
        # 4. Diart 프로세서 시작
        print("\n4️⃣ Diart 프로세서 시작...")
        diart_process = run_command("python diart_whisper_api.py", "Diart 프로세서")
        if diart_process:
            processes.append(("Diart 프로세서", diart_process))
        
        print("\n✅ 모든 프로세스가 시작되었습니다!")
        print("🌐 웹 인터페이스: http://localhost:5002")
        print("🔧 API 서버: http://localhost:5001")
        print("\n💡 사용법:")
        print("1. 웹 브라우저에서 http://localhost:5002 접속")
        print("2. 회의 주제와 참가자 수 입력")
        print("3. '회의 시작' 버튼 클릭")
        print("4. 마이크로 음성 입력 시작")
        print("5. 회의 종료 시 '회의 종료' 버튼 클릭")
        print("\n⏹️  종료하려면 Ctrl+C를 누르세요.")
        
        # 프로세스 모니터링
        while True:
            time.sleep(1)
            for name, process in processes:
                if process.poll() is not None:
                    print(f"⚠️  {name}가 종료되었습니다.")
                    return_code = process.returncode
                    if return_code != 0:
                        stdout, stderr = process.communicate()
                        print(f"❌ {name} 오류 (코드: {return_code}):")
                        if stderr:
                            print(f"오류: {stderr}")
                        if stdout:
                            print(f"출력: {stdout}")
    
    except KeyboardInterrupt:
        print("\n\n🛑 시스템 종료 요청됨...")
    
    finally:
        # 모든 프로세스 종료
        print("🔄 프로세스 종료 중...")
        for name, process in processes:
            if process and process.poll() is None:
                print(f"⏹️  {name} 종료 중...")
                try:
                    process.terminate()
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"⚠️  {name} 강제 종료...")
                    process.kill()
                except Exception as e:
                    print(f"❌ {name} 종료 오류: {e}")
        
        print("✅ 시스템이 종료되었습니다.")

if __name__ == "__main__":
    main()