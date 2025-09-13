#!/bin/bash
# LLM 프로세스 실행 스크립트

echo "🧠 Starting LLM Evaluation Process..."
echo "======================================="

# Change to project directory
cd "$(dirname "$0")"

# Activate conda environment
source ~/.zshrc
conda activate llm

# Check if environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "llm" ]]; then
    echo "❌ Failed to activate llm environment"
    exit 1
fi

echo "✅ LLM environment activated"
echo "📦 Python: $(which python)"
echo "🔍 Starting LLM evaluator..."

# Run LLM process
python llm_process/llm_evaluator.py