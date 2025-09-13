#!/bin/bash
# 웹 인터페이스 프로세스 실행 스크립트

echo "🌐 Starting Web Interface..."
echo "============================"

# Change to project directory
cd "$(dirname "$0")"

# Activate conda environment
source ~/.zshrc
conda activate interface

# Check if environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "interface" ]]; then
    echo "❌ Failed to activate interface environment"
    exit 1
fi

echo "✅ Interface environment activated"
echo "📦 Python: $(which python)"

# Install dependencies if missing
echo "📦 Installing dependencies..."
pip install flask flask-socketio gevent reportlab

# Verify Flask installation
python -c "import flask; print('✅ Flask verified')" || {
    echo "❌ Flask installation failed"
    exit 1
}

echo "🔍 Starting web interface..."
echo "🌐 Open http://localhost:8001 in your browser"

# Run interface process
python interface_process/app.py