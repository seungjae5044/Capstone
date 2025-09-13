#!/usr/bin/env python3
"""
실시간 회의 평가 시스템 실행 스크립트
"""

import subprocess
import sys
import time
import signal
import os
from pathlib import Path

def run_command(command, name, cwd=None, env=None):
    """명령어 실행"""
    print(f"🚀 {name} 시작 중...")
    try:
        # 환경 변수 설정
        process_env = os.environ.copy()
        if env:
            process_env.update(env)
        
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=cwd,
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return process
    except Exception as e:
        print(f"❌ {name} 시작 실패: {e}")
        return None

def get_conda_env_path(env_name):
    """conda 환경 경로 가져오기"""
    try:
        result = subprocess.run(
            f"conda info --envs | grep {env_name}",
            shell=True,
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            # 환경 경로 추출
            lines = result.stdout.strip().split('\n')
            for line in lines:
                if env_name in line:
                    parts = line.split()
                    if len(parts) >= 2:
                        return parts[-1]  # 마지막 부분이 경로
        return None
    except Exception:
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
        # conda 환경 경로들 가져오기
        interface_env = get_conda_env_path("interface")
        llm_env = get_conda_env_path("llm")
        diart_env = get_conda_env_path("diart")
        
        print(f"📁 환경 경로:")
        print(f"  interface: {interface_env}")
        print(f"  llm: {llm_env}")
        print(f"  diart: {diart_env}")
        
        # 1. API 서버 시작 (interface 환경)
        print("\n1️⃣ API 서버 시작...")
        api_env = {}
        if interface_env:
            api_env['CONDA_DEFAULT_ENV'] = 'interface'
            api_env['PATH'] = f"{interface_env}/bin:{os.environ.get('PATH', '')}"
        
        api_process = run_command(
            f"python api_server.py",
            "API 서버",
            cwd=project_dir,
            env=api_env
        )
        if api_process:
            processes.append(("API 서버", api_process))
        time.sleep(3)  # API 서버 시작 대기
        
        # 2. 웹 인터페이스 시작 (interface 환경)
        print("\n2️⃣ 웹 인터페이스 시작...")
        web_env = {}
        if interface_env:
            web_env['CONDA_DEFAULT_ENV'] = 'interface'
            web_env['PATH'] = f"{interface_env}/bin:{os.environ.get('PATH', '')}"
        
        web_process = run_command(
            f"python web_interface.py",
            "웹 인터페이스",
            cwd=project_dir,
            env=web_env
        )
        if web_process:
            processes.append(("웹 인터페이스", web_process))
        time.sleep(3)  # 웹 인터페이스 시작 대기
        
        # 3. LLM 평가기 시작 (llm 환경)
        print("\n3️⃣ LLM 평가기 시작...")
        llm_env_vars = {}
        if llm_env:
            llm_env_vars['CONDA_DEFAULT_ENV'] = 'llm'
            llm_env_vars['PATH'] = f"{llm_env}/bin:{os.environ.get('PATH', '')}"
        
        llm_process = run_command(
            f"python llm_evaluator.py",
            "LLM 평가기",
            cwd=project_dir,
            env=llm_env_vars
        )
        if llm_process:
            processes.append(("LLM 평가기", llm_process))
        time.sleep(3)  # LLM 평가기 시작 대기
        
        # 4. Diart 프로세서 시작 (diart 환경) - 새로운 통합 버전 사용
        print("\n4️⃣ Diart 프로세서 시작...")
        diart_env_vars = {}
        if diart_env:
            diart_env_vars['CONDA_DEFAULT_ENV'] = 'diart'
            diart_env_vars['PATH'] = f"{diart_env}/bin:{os.environ.get('PATH', '')}"
        
        diart_process = run_command(
            f"python diart_whisper_api.py",
            "Diart 프로세서",
            cwd=project_dir,
            env=diart_env_vars
        )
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