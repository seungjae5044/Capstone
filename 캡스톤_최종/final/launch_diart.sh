#!/bin/bash

# Premium Diart 프로세스 시작 스크립트
echo "🎤 Starting Premium Diart STT + Speaker Diarization..."

# Conda 환경 활성화
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diart

if [ $? -ne 0 ]; then
    echo "❌ Failed to activate diart conda environment"
    echo "💡 Please make sure 'diart' conda environment exists"
    exit 1
fi

echo "✅ Activated diart environment"

# OpenMP 중복 라이브러리 문제 해결
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

# 현재 디렉토리 확인 (final 폴더)
cd "$(dirname "$0")"

if [ ! -f "diart_processor.py" ]; then
    echo "❌ diart_processor.py not found in final directory"
    exit 1
fi

echo "🚀 Starting Premium Diart processor..."

# Redis 연결 확인
if ! redis-cli ping > /dev/null 2>&1; then
    echo "⚠️  Redis server not running. Starting Redis first..."
    ./start_redis.sh
fi

# 회의 주제 환경 변수에서 가져오기 (없으면 기본값 사용)
MEETING_TOPIC=${MEETING_TOPIC:-"새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안"}

# Premium Diart 실행 (마이크 입력 모드)
python diart_processor.py --source microphone --topic "$MEETING_TOPIC" --model small

echo "🛑 Premium Diart process ended"