#!/bin/bash

# 실시간 모니터 시작 스크립트
echo "📊 Starting Realtime Evaluation Monitor..."

# Conda 환경 활성화 (llm 환경 사용)
source ~/anaconda3/etc/profile.d/conda.sh
conda activate llm

if [ $? -ne 0 ]; then
    echo "❌ Failed to activate llm conda environment"
    echo "💡 Please make sure 'llm' conda environment exists"
    exit 1
fi

echo "✅ Activated llm environment"

# 현재 디렉토리로 이동
cd "$(dirname "$0")"

if [ ! -f "realtime_monitor.py" ]; then
    echo "❌ realtime_monitor.py not found"
    exit 1
fi

echo "🚀 Starting realtime monitor..."

# Redis 연결 확인
if ! redis-cli ping > /dev/null 2>&1; then
    echo "⚠️  Redis server not running. Starting Redis first..."
    ./start_redis.sh
fi

# 모니터 실행
python realtime_monitor.py

echo "🛑 Monitor ended"