#!/bin/bash

# Premium 회의 평가 시스템 전체 시작 스크립트
clear
echo "🎯 Premium 회의 발언 평가 시스템"
echo "=================================================="
echo "🔥 새로운 Premium Diart 프로세서 포함!"
echo "🎨 아름다운 Terminal UI"
echo "🚀 향상된 안정성 및 성능"
echo "=================================================="
echo

# 함수 정의
cleanup() {
    echo
    echo "🛑 시스템 종료 중..."
    
    # 모든 백그라운드 프로세스 종료
    if [[ -n $DIART_PID ]]; then
        kill $DIART_PID 2>/dev/null
        echo "🎤 Diart 프로세스 종료"
    fi
    
    if [[ -n $LLM_PID ]]; then
        kill $LLM_PID 2>/dev/null
        echo "🧠 LLM 프로세스 종료"
    fi
    
    if [[ -n $MONITOR_PID ]]; then
        kill $MONITOR_PID 2>/dev/null
        echo "📊 모니터 프로세스 종료"
    fi
    
    echo "✅ 시스템 종료 완료"
    exit 0
}

# Ctrl+C 시그널 처리
trap cleanup SIGINT SIGTERM

# 1. Redis 서버 시작
echo "1️⃣  Redis 서버 시작..."
./start_redis.sh
if [ $? -ne 0 ]; then
    echo "❌ Redis 서버 시작 실패"
    exit 1
fi
echo

# 2. 스크립트들 실행 권한 확인
chmod +x launch_diart.sh launch_llm.sh launch_monitor.sh

# 3. 사용자에게 회의 주제 입력 받기
echo "📝 회의 주제를 입력하세요 (엔터키를 누르면 기본 주제 사용):"
read -p "주제: " MEETING_TOPIC

if [ -z "$MEETING_TOPIC" ]; then
    MEETING_TOPIC="새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안"
fi

echo "✅ 회의 주제: $MEETING_TOPIC"
echo

# 4. 시스템 시작 방법 선택
echo "🚀 시스템 시작 방법을 선택하세요:"
echo "1. 전체 자동 시작 (권장)"
echo "2. 단계별 수동 시작"
echo

read -p "선택 (1-2): " START_MODE

if [ "$START_MODE" = "2" ]; then
    echo
    echo "📋 수동 시작 가이드:"
    echo "1. 터미널 1: ./launch_diart.sh"
    echo "2. 터미널 2: ./launch_llm.sh"
    echo "3. 터미널 3: ./launch_monitor.sh"
    echo
    echo "각 터미널에서 위 명령어를 실행하세요."
    exit 0
fi

# 5. 전체 자동 시작
echo
echo "🚀 전체 시스템 자동 시작..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

# LLM 프로세서 백그라운드 시작
echo "2️⃣  LLM 평가 프로세서 시작..."
./launch_llm.sh > llm_processor.log 2>&1 &
LLM_PID=$!
sleep 3

# Premium Diart 프로세서 백그라운드 시작
echo "3️⃣  Premium Diart STT 프로세서 시작..."
echo "    🎨 Rich UI 기반 실시간 모니터링"
echo "    🎤 향상된 마이크 처리"
echo "    🔗 Redis 통신 통합"
export MEETING_TOPIC="$MEETING_TOPIC"
./launch_diart.sh > diart_processor.log 2>&1 &
DIART_PID=$!
sleep 5

# 모니터 포그라운드 시작 (사용자가 볼 수 있도록)
echo "4️⃣  실시간 모니터 시작..."
echo
echo "💡 모니터가 시작됩니다. Ctrl+C로 전체 시스템을 종료할 수 있습니다."
sleep 2

./launch_monitor.sh

# 모니터가 종료되면 전체 시스템 종료
cleanup