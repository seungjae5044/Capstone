"""
FastAPI 기반 웹 인터페이스
실시간 회의 모니터링 및 제어
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
import logging
from typing import List, Dict, Any
import json
import asyncio
from datetime import datetime
import uuid

from src.config.settings import WEB_SETTINGS
from src.llm.evaluator import get_global_evaluator
from src.core.session_manager import SessionManager

logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="MeetingProgram",
    description="실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)",
    version="1.0.0"
)

# WebSocket 연결 관리
class ConnectionManager:
    """WebSocket 연결 관리자"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket 연결 추가: {len(self.active_connections)}개 활성")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info(f"WebSocket 연결 해제: {len(self.active_connections)}개 활성")

    async def broadcast(self, message: dict):
        """모든 연결에 메시지 브로드캐스트"""
        if self.active_connections:
            disconnect_list = []
            for connection in self.active_connections:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"WebSocket 전송 실패: {e}")
                    disconnect_list.append(connection)

            # 실패한 연결 제거
            for connection in disconnect_list:
                try:
                    self.active_connections.remove(connection)
                except ValueError:
                    pass

manager = ConnectionManager()
session_manager = SessionManager()

# 메인 페이지
@app.get("/", response_class=HTMLResponse)
async def get_main_page(request: Request):
    """메인 대시보드 페이지"""
    return HTMLResponse(content="""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MeetingProgram - 실시간 회의 평가</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body class="bg-gray-100">
    <div class="container mx-auto p-4">
        <!-- 헤더 -->
        <header class="bg-white rounded-lg shadow-md p-6 mb-6">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">🎯 MeetingProgram</h1>
            <p class="text-gray-600">실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)</p>
        </header>

        <!-- 제어 패널 -->
        <div class="bg-white rounded-lg shadow-md p-6 mb-6">
            <h2 class="text-xl font-semibold mb-4">회의 제어</h2>
            <div class="flex space-x-4 mb-4">
                <input type="text" id="meetingTopic" placeholder="회의 주제" class="flex-1 p-2 border rounded">
                <input type="number" id="participantCount" placeholder="참여자 수" value="2" min="1" max="10" class="w-24 p-2 border rounded">
            </div>
            <div class="flex space-x-4">
                <button id="startBtn" class="bg-green-500 hover:bg-green-600 text-white px-6 py-2 rounded">
                    🎤 회의 시작
                </button>
                <button id="stopBtn" class="bg-red-500 hover:bg-red-600 text-white px-6 py-2 rounded" disabled>
                    ⏹️ 회의 중지
                </button>
                <button id="reportBtn" class="bg-blue-500 hover:bg-blue-600 text-white px-6 py-2 rounded" disabled>
                    📊 보고서 생성
                </button>
            </div>
        </div>

        <!-- 실시간 상태 -->
        <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
            <!-- 현재 상태 -->
            <div class="bg-white rounded-lg shadow-md p-6">
                <h3 class="text-lg font-semibold mb-4">현재 상태</h3>
                <div id="status" class="text-gray-600">대기 중...</div>
                <div id="currentSpeaker" class="mt-2 text-sm text-gray-500"></div>
            </div>

            <!-- 전체 통계 -->
            <div class="bg-white rounded-lg shadow-md p-6">
                <h3 class="text-lg font-semibold mb-4">전체 통계</h3>
                <div class="grid grid-cols-2 gap-4">
                    <div>
                        <div class="text-sm text-gray-500">총 발언</div>
                        <div id="totalStatements" class="text-2xl font-bold">0</div>
                    </div>
                    <div>
                        <div class="text-sm text-gray-500">화자 수</div>
                        <div id="totalSpeakers" class="text-2xl font-bold">0</div>
                    </div>
                    <div>
                        <div class="text-sm text-gray-500">평균 주제일치성</div>
                        <div id="avgTopic" class="text-2xl font-bold">0.0</div>
                    </div>
                    <div>
                        <div class="text-sm text-gray-500">평균 신규성</div>
                        <div id="avgNovelty" class="text-2xl font-bold">0.0</div>
                    </div>
                </div>
            </div>
        </div>

        <!-- 실시간 발언 피드 -->
        <div class="bg-white rounded-lg shadow-md p-6 mb-6">
            <h3 class="text-lg font-semibold mb-4">실시간 발언</h3>
            <div id="transcriptionFeed" class="space-y-2 max-h-96 overflow-y-auto">
                <div class="text-gray-500 text-center">발언을 기다리는 중...</div>
            </div>
        </div>

        <!-- 화자별 통계 -->
        <div class="bg-white rounded-lg shadow-md p-6">
            <h3 class="text-lg font-semibold mb-4">화자별 통계</h3>
            <div id="speakerStats" class="overflow-x-auto">
                <table class="min-w-full table-auto">
                    <thead class="bg-gray-50">
                        <tr>
                            <th class="px-4 py-2 text-left">화자</th>
                            <th class="px-4 py-2 text-left">발언 수</th>
                            <th class="px-4 py-2 text-left">주제일치성</th>
                            <th class="px-4 py-2 text-left">신규성</th>
                            <th class="px-4 py-2 text-left">기여도</th>
                        </tr>
                    </thead>
                    <tbody id="speakerStatsBody">
                        <tr>
                            <td colspan="5" class="px-4 py-2 text-center text-gray-500">데이터 없음</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        // WebSocket 연결
        const ws = new WebSocket(`ws://localhost:${location.port || 8000}/ws`);
        let isConnected = false;
        let currentSession = null;

        const startBtn = document.getElementById('startBtn');
        const stopBtn = document.getElementById('stopBtn');
        const reportBtn = document.getElementById('reportBtn');

        ws.onopen = function() {
            isConnected = true;
            console.log('WebSocket 연결됨');
        };

        ws.onclose = function() {
            isConnected = false;
            console.log('WebSocket 연결 해제됨');
        };

        ws.onmessage = function(event) {
            const data = JSON.parse(event.data);
            handleWebSocketMessage(data);
        };

        // 메시지 핸들러
        function handleWebSocketMessage(data) {
            switch(data.type) {
                case 'transcription':
                    addTranscription(data);
                    break;
                case 'evaluation':
                    updateEvaluation(data);
                    break;
                case 'stats_update':
                    updateStats(data);
                    break;
                case 'session_status':
                    updateSessionStatus(data);
                    break;
            }
        }

        // 발언 추가
        function addTranscription(data) {
            const feed = document.getElementById('transcriptionFeed');
            const item = document.createElement('div');
            item.className = 'border-l-4 border-blue-400 pl-4 py-2';
            item.innerHTML = `
                <div class="flex justify-between">
                    <span class="font-semibold text-blue-600">${data.speaker_id}</span>
                    <span class="text-sm text-gray-500">${new Date().toLocaleTimeString()}</span>
                </div>
                <div class="mt-1">${data.text}</div>
            `;

            if (feed.firstChild && feed.firstChild.classList.contains('text-gray-500')) {
                feed.removeChild(feed.firstChild);
            }

            feed.insertBefore(item, feed.firstChild);

            // 최대 20개만 유지
            while (feed.children.length > 20) {
                feed.removeChild(feed.lastChild);
            }
        }

        // 평가 업데이트
        function updateEvaluation(data) {
            // 최근 발언에 평가 점수 추가
            const feed = document.getElementById('transcriptionFeed');
            if (feed.firstChild && !feed.firstChild.classList.contains('text-gray-500')) {
                const scoreDiv = document.createElement('div');
                scoreDiv.className = 'mt-2 text-sm';
                scoreDiv.innerHTML = `
                    <span class="bg-green-100 text-green-800 px-2 py-1 rounded">주제: ${data.topic_relevance.toFixed(1)}</span>
                    <span class="bg-blue-100 text-blue-800 px-2 py-1 rounded ml-2">신규성: ${data.novelty.toFixed(1)}</span>
                `;
                feed.firstChild.appendChild(scoreDiv);
            }
        }

        // 통계 업데이트
        function updateStats(data) {
            const stats = data.overall_stats;
            document.getElementById('totalStatements').textContent = stats.total_evaluations || 0;
            document.getElementById('totalSpeakers').textContent = stats.total_speakers || 0;
            document.getElementById('avgTopic').textContent = (stats.avg_topic_relevance || 0).toFixed(1);
            document.getElementById('avgNovelty').textContent = (stats.avg_novelty || 0).toFixed(1);

            // 화자별 통계 테이블 업데이트
            updateSpeakerStatsTable(data.speaker_stats);
        }

        // 화자별 통계 테이블 업데이트
        function updateSpeakerStatsTable(speakerStats) {
            const tbody = document.getElementById('speakerStatsBody');
            tbody.innerHTML = '';

            if (!speakerStats || Object.keys(speakerStats).length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" class="px-4 py-2 text-center text-gray-500">데이터 없음</td></tr>';
                return;
            }

            for (const [speakerId, stats] of Object.entries(speakerStats)) {
                const row = document.createElement('tr');
                row.className = 'border-t';
                row.innerHTML = `
                    <td class="px-4 py-2 font-semibold">${speakerId}</td>
                    <td class="px-4 py-2">${stats.total_statements}</td>
                    <td class="px-4 py-2">${stats.avg_topic_relevance.toFixed(1)}</td>
                    <td class="px-4 py-2">${stats.avg_novelty.toFixed(1)}</td>
                    <td class="px-4 py-2">${stats.total_contribution_ratio.toFixed(1)}%</td>
                `;
                tbody.appendChild(row);
            }
        }

        // 세션 상태 업데이트
        function updateSessionStatus(data) {
            const status = document.getElementById('status');
            const currentSpeaker = document.getElementById('currentSpeaker');

            if (data.is_active) {
                status.textContent = '🎤 회의 진행 중';
                status.className = 'text-green-600 font-semibold';
                startBtn.disabled = true;
                stopBtn.disabled = false;
                reportBtn.disabled = true;
            } else {
                status.textContent = '⏸️ 대기 중';
                status.className = 'text-gray-600';
                startBtn.disabled = false;
                stopBtn.disabled = true;
                reportBtn.disabled = false;
            }

            if (data.current_speaker) {
                currentSpeaker.textContent = `현재 화자: ${data.current_speaker}`;
            } else {
                currentSpeaker.textContent = '';
            }
        }

        // 버튼 이벤트
        startBtn.addEventListener('click', async function() {
            const topic = document.getElementById('meetingTopic').value || '일반 회의';
            const participants = parseInt(document.getElementById('participantCount').value) || 2;

            try {
                const response = await fetch('/api/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ topic, participants })
                });

                if (response.ok) {
                    const result = await response.json();
                    currentSession = result.session_id;
                } else {
                    alert('회의 시작 실패');
                }
            } catch (error) {
                alert('오류: ' + error.message);
            }
        });

        stopBtn.addEventListener('click', async function() {
            if (!currentSession) return;

            try {
                const response = await fetch(`/api/stop/${currentSession}`, { method: 'POST' });
                if (response.ok) {
                    currentSession = null;
                } else {
                    alert('회의 중지 실패');
                }
            } catch (error) {
                alert('오류: ' + error.message);
            }
        });

        reportBtn.addEventListener('click', async function() {
            try {
                const response = await fetch('/api/report');
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.style.display = 'none';
                    a.href = url;
                    a.download = 'meeting_report.json';
                    document.body.appendChild(a);
                    a.click();
                    window.URL.revokeObjectURL(url);
                } else {
                    alert('보고서 생성 실패');
                }
            } catch (error) {
                alert('오류: ' + error.message);
            }
        });
    </script>
</body>
</html>
    """)

# WebSocket 엔드포인트
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # 클라이언트에서 메시지를 받으면 처리
            message = json.loads(data)
            # 현재는 단순히 echo
            await websocket.send_json({"type": "echo", "data": message})
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# API 엔드포인트들
@app.post("/api/start")
async def start_meeting(request: Dict[str, Any]):
    """회의 시작"""
    try:
        topic = request.get("topic", "일반 회의")
        participants = request.get("participants", 2)

        session_id = await session_manager.start_session(topic, participants)

        # WebSocket으로 상태 브로드캐스트
        await manager.broadcast({
            "type": "session_status",
            "is_active": True,
            "session_id": session_id,
            "topic": topic
        })

        return {"success": True, "session_id": session_id, "message": "회의가 시작되었습니다."}

    except Exception as e:
        logger.error(f"회의 시작 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/stop/{session_id}")
async def stop_meeting(session_id: str):
    """회의 중지"""
    try:
        await session_manager.stop_session(session_id)

        # WebSocket으로 상태 브로드캐스트
        await manager.broadcast({
            "type": "session_status",
            "is_active": False,
            "session_id": session_id
        })

        return {"success": True, "message": "회의가 중지되었습니다."}

    except Exception as e:
        logger.error(f"회의 중지 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/status")
async def get_status():
    """현재 상태 조회"""
    try:
        status = await session_manager.get_current_status()
        return status

    except Exception as e:
        logger.error(f"상태 조회 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/report")
async def generate_report():
    """보고서 생성 및 다운로드"""
    try:
        evaluator = get_global_evaluator()
        report_data = evaluator.export_results()

        return JSONResponse(
            content=report_data,
            headers={"Content-Disposition": "attachment; filename=meeting_report.json"}
        )

    except Exception as e:
        logger.error(f"보고서 생성 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# 헬스 체크
@app.get("/health")
async def health_check():
    """헬스 체크"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# 정적 파일 제공을 위한 설정 (필요시)
# app.mount("/static", StaticFiles(directory="static"), name="static")

# 전역 브로드캐스트 함수
async def broadcast_transcription(text: str, speaker_id: str):
    """발언 브로드캐스트"""
    await manager.broadcast({
        "type": "transcription",
        "text": text,
        "speaker_id": speaker_id,
        "timestamp": datetime.now().isoformat()
    })

async def broadcast_evaluation(evaluation_result):
    """평가 결과 브로드캐스트"""
    await manager.broadcast({
        "type": "evaluation",
        "topic_relevance": evaluation_result.topic_relevance,
        "novelty": evaluation_result.novelty,
        "speaker_id": evaluation_result.speaker_id,
        "timestamp": evaluation_result.timestamp.isoformat()
    })

async def broadcast_stats_update():
    """통계 업데이트 브로드캐스트"""
    evaluator = get_global_evaluator()
    overall_stats = evaluator.get_overall_statistics()
    speaker_stats = {k: v.to_dict() for k, v in evaluator.get_speaker_statistics().items()}

    await manager.broadcast({
        "type": "stats_update",
        "overall_stats": overall_stats,
        "speaker_stats": speaker_stats
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=WEB_SETTINGS["host"],
        port=WEB_SETTINGS["port"],
        log_level=WEB_SETTINGS["log_level"]
    )