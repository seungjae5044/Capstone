#!/usr/bin/env python3
"""
MeetingEval 실행 스크립트
"""
import sys
import os

# 프로젝트 루트 디렉토리를 Python 경로에 추가
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 메인 함수 실행
from src.app import main

if __name__ == "__main__":
    main()