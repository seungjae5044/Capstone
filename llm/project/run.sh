#!/bin/bash

# 실시간 회의 평가 시스템 실행 스크립트

echo "🎯 실시간 회의 평가 시스템"
echo "=========================="

# Python 버전 확인
echo "Python 버전 확인 중..."
python --version

# 필요한 conda 환경 확인
echo "Conda 환경 확인 중..."
if ! conda env list | grep -q "diart"; then
    echo "❌ diart 환경이 없습니다. environment_diart.yml로 환경을 생성하세요."
    echo "conda env create -f ../environment_diart.yml"
    exit 1
fi

if ! conda env list | grep -q "llm"; then
    echo "❌ llm 환경이 없습니다. environment_llm.yml로 환경을 생성하세요."
    echo "conda env create -f ../environment_llm.yml"
    exit 1
fi

echo "✅ 모든 conda 환경이 준비되었습니다."

# Base 환경 의존성 설치 (필요시)
echo "Base 환경 의존성 확인 중..."
pip install -r requirements.txt --quiet

# 테스트 실행 (선택사항)
echo ""
read -p "시스템 테스트를 먼저 실행하시겠습니까? (y/N): " test_choice
if [[ $test_choice == "y" || $test_choice == "Y" ]]; then
    echo "🧪 시스템 테스트 실행 중..."
    python test_system.py
    if [ $? -ne 0 ]; then
        echo "❌ 시스템 테스트 실패. 설정을 확인하세요."
        exit 1
    fi
fi

# 메인 시스템 실행
echo ""
echo "🚀 메인 시스템을 시작합니다..."
echo "Ctrl+C로 종료할 수 있습니다."
echo ""

python main.py 