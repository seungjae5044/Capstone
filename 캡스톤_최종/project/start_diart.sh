#!/bin/bash
# DIART 프로세스 실행 스크립트

echo "🎤 Starting DIART Audio Processing..."
echo "===================================="

# Change to project directory
cd "$(dirname "$0")"

# Activate conda environment
source ~/.zshrc
conda activate diart

# Check if environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "diart" ]]; then
    echo "❌ Failed to activate diart environment"
    exit 1
fi

echo "✅ DIART environment activated"
echo "📦 Python: $(which python)"
echo "🔍 Starting DIART processor..."

# Install dependencies if missing
echo "📦 Installing dependencies..."
pip install -r diart_process/requirements.txt

# Verify installations
python -c "import diart; print('✅ diart verified')" || {
    echo "❌ diart installation failed"
    exit 1
}

# Run DIART process
python diart_process/diart_processor.py