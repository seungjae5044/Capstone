#!/bin/bash

# LLM 프로세서 시작 스크립트
echo "🧠 Starting LLM Evaluation Processor..."

# Conda 환경 활성화
source ~/anaconda3/etc/profile.d/conda.sh
conda activate llm

if [ $? -ne 0 ]; then
    echo "❌ Failed to activate llm conda environment"
    echo "💡 Please make sure 'llm' conda environment exists"
    exit 1
fi

echo "✅ Activated llm environment"

# OpenMP 중복 라이브러리 문제 해결
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

# 현재 디렉토리로 이동
cd "$(dirname "$0")"

if [ ! -f "llm_processor.py" ]; then
    echo "❌ llm_processor.py not found"
    exit 1
fi

if [ ! -f "meeting_evaluator.py" ]; then
    echo "❌ meeting_evaluator.py not found"
    exit 1
fi

echo "🚀 Starting LLM processor..."

# Redis 연결 확인
if ! redis-cli ping > /dev/null 2>&1; then
    echo "⚠️  Redis server not running. Starting Redis first..."
    ./start_redis.sh
fi

# LLM 프로세서 실행 (사용자 입력으로 주제 받음)
python llm_processor.py

echo "🛑 LLM processor ended"