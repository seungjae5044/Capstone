#!/bin/bash

# Redis 서버 시작 스크립트
echo "🔴 Starting Redis server..."

# Redis가 이미 실행 중인지 확인
if pgrep -x "redis-server" > /dev/null; then
    echo "✅ Redis server is already running"
else
    # Redis 서버 시작
    redis-server --daemonize yes --port 6379
    
    # 잠시 대기 후 연결 확인
    sleep 2
    
    if redis-cli ping > /dev/null 2>&1; then
        echo "✅ Redis server started successfully"
    else
        echo "❌ Failed to start Redis server"
        exit 1
    fi
fi

# Redis 정보 출력
echo "📊 Redis server info:"
echo "   Host: localhost"
echo "   Port: 6379"
echo "   Status: $(redis-cli ping 2>/dev/null || echo 'FAILED')"