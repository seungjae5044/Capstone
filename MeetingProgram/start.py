#!/usr/bin/env python3
"""
MeetingProgram 시작 스크립트
간단하고 안정적인 실행을 위한 스크립트
"""
import sys
import os
from pathlib import Path

def main():
    # 프로젝트 루트 경로 설정
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))

    # 환경 변수 설정
    os.environ['PYTHONPATH'] = str(project_root)

    print("🎯 MeetingProgram - 실시간 회의 평가 시스템")
    print("=" * 60)
    print(f"📍 웹 인터페이스: http://localhost:8000")
    print(f"🧠 AI 모델: Google Gemma-3-270M")
    print(f"🎤 음성 인식: Whisper + Diart")
    print(f"💻 최적화: Apple Silicon MPS")
    print("=" * 60)

    try:
        # 직접 import하여 실행
        from src.core.app import MeetingProgramApp
        import asyncio

        app_instance = MeetingProgramApp()
        asyncio.run(app_instance.run())

    except KeyboardInterrupt:
        print("\n⏹️ 프로그램이 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()