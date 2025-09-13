#!/bin/bash

# 🎯 Premium Meeting System - 통합 인터페이스 실행
echo "🎯 Premium Meeting Evaluation System"
echo "통합 인터페이스 시작 중..."
echo

# 현재 디렉토리로 이동
cd "$(dirname "$0")"

# 환경 변수 설정
echo "🔧 환경 변수 설정 중..."
source ./setup_environment.sh

# Python 환경 확인
if ! command -v python &> /dev/null; then
    echo "❌ Python이 설치되어 있지 않습니다."
    exit 1
fi

# 통합 인터페이스 실행
echo "🚀 통합 인터페이스 실행..."
python meeting_system_interface.py

echo "👋 시스템이 종료되었습니다."