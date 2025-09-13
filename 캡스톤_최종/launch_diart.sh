#!/bin/bash

# Diart 프로세스 시작 스크립트
echo "🎤 Starting Diart STT + Speaker Diarization..."

# Conda 환경 활성화
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diart

if [ $? -ne 0 ]; then
    echo "❌ Failed to activate diart conda environment"
    echo "💡 Please make sure 'diart' conda environment exists"
    exit 1
fi

echo "✅ Activated diart environment"

# 디렉토리 이동
cd "$(dirname "$0")/diart"

if [ ! -f "unified_diart.py" ]; then
    echo "❌ unified_diart.py not found in diart directory"
    exit 1
fi

echo "🚀 Starting unified diart..."

# Redis 연결 확인
if ! redis-cli ping > /dev/null 2>&1; then
    echo "⚠️  Redis server not running. Starting Redis first..."
    ../start_redis.sh
fi

# 회의 주제 환경 변수에서 가져오기 (없으면 기본값 사용)
MEETING_TOPIC=${MEETING_TOPIC:-"새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안"}

# Diart 실행 (마이크 입력 모드)
python unified_diart.py --source microphone --output-format redis --meeting-topic "$MEETING_TOPIC"

echo "🛑 Diart process ended"