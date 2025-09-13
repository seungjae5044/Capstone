#!/usr/bin/env python3
"""
웹 인터페이스 - 실시간 회의 데이터 시각화
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
import json
import asyncio
import time
from typing import List, Dict, Any
import uvicorn
from pathlib import Path
import threading

from communication import CommunicationManager

class WebInterface:
    """웹 인터페이스 관리자"""
    
    def __init__(self, comm_manager: CommunicationManager):
        self.comm_manager = comm_manager
        self.app = FastAPI(title="실시간 회의 평가 시스템")
        self.active_connections: List[WebSocket] = []
        
        self._setup_routes()
        
    def _setup_routes(self):
        """라우트 설정"""
        
        @self.app.get("/", response_class=HTMLResponse)
        async def read_root():
            return self._get_html_content()
        
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await self._handle_websocket(websocket)
        
        @self.app.get("/api/stats")
        async def get_stats():
            """현재 통계 조회"""
            return {
                "speaker_stats": dict(self.comm_manager.shared_stats),
                "config": dict(self.comm_manager.shared_config),
                "is_running": self.comm_manager.is_running.value
            }
    
    async def _handle_websocket(self, websocket: WebSocket):
        """웹소켓 연결 처리"""
        await websocket.accept()
        self.active_connections.append(websocket)
        
        try:
            while True:
                # 클라이언트로부터 메시지 대기 (연결 유지용)
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                
                # 실시간 데이터 전송
                await self._send_live_data(websocket)
                
        except WebSocketDisconnect:
            self.active_connections.remove(websocket)
        except Exception as e:
            print(f"웹소켓 오류: {e}")
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
    
    async def _send_live_data(self, websocket: WebSocket):
        """실시간 데이터 전송"""
        try:
            data = {
                "type": "live_update",
                "transcriptions": list(self.comm_manager.live_transcriptions)[-10:],  # 최근 10개
                "evaluations": list(self.comm_manager.live_evaluations)[-10:],
                "speaker_stats": dict(self.comm_manager.shared_stats),
                "timestamp": time.time()
            }
            await websocket.send_text(json.dumps(data, ensure_ascii=False))
        except Exception as e:
            print(f"실시간 데이터 전송 오류: {e}")
    
    def _get_html_content(self) -> str:
        """HTML 컨텐츠 반환"""
        return """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>실시간 회의 평가 시스템</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            min-height: 100vh;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .header {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        }
        
        .header h1 {
            color: #4a5568;
            margin-bottom: 10px;
            font-size: 2rem;
        }
        
        .status {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .status-indicator {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: #48bb78;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        
        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        }
        
        .card h2 {
            color: #4a5568;
            margin-bottom: 15px;
            font-size: 1.25rem;
        }
        
        .transcription-item {
            padding: 10px;
            margin: 8px 0;
            border-radius: 8px;
            border-left: 4px solid;
        }
        
        .speaker-0 {
            background: rgba(239, 68, 68, 0.1);
            border-color: #ef4444;
        }
        
        .speaker-1 {
            background: rgba(34, 197, 94, 0.1);
            border-color: #22c55e;
        }
        
        .speaker-2 {
            background: rgba(59, 130, 246, 0.1);
            border-color: #3b82f6;
        }
        
        .speaker-label {
            font-weight: bold;
            font-size: 0.875rem;
            margin-bottom: 5px;
        }
        
        .transcription-text {
            line-height: 1.5;
        }
        
        .evaluation-scores {
            display: flex;
            gap: 15px;
            margin-top: 8px;
            font-size: 0.875rem;
        }
        
        .score {
            background: rgba(99, 102, 241, 0.1);
            padding: 4px 8px;
            border-radius: 4px;
            border: 1px solid rgba(99, 102, 241, 0.3);
        }
        
        .stats-card {
            grid-column: 1 / -1;
        }
        
        .speaker-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
        }
        
        .speaker-stat {
            background: rgba(245, 245, 245, 0.8);
            padding: 15px;
            border-radius: 10px;
            border: 2px solid;
        }
        
        .stat-value {
            font-size: 1.5rem;
            font-weight: bold;
            margin: 8px 0;
        }
        
        .stat-label {
            color: #666;
            font-size: 0.875rem;
        }
        
        .scrollable {
            max-height: 400px;
            overflow-y: auto;
        }
        
        .scrollable::-webkit-scrollbar {
            width: 6px;
        }
        
        .scrollable::-webkit-scrollbar-track {
            background: rgba(0, 0, 0, 0.1);
            border-radius: 3px;
        }
        
        .scrollable::-webkit-scrollbar-thumb {
            background: rgba(0, 0, 0, 0.3);
            border-radius: 3px;
        }
        
        .empty-state {
            text-align: center;
            color: #666;
            font-style: italic;
            padding: 40px 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 실시간 회의 평가 시스템</h1>
            <div class="status">
                <div class="status-indicator"></div>
                <span id="status-text">실시간 모니터링 중...</span>
            </div>
        </div>
        
        <div class="grid">
            <div class="card">
                <h2>🎤 실시간 음성 인식</h2>
                <div id="transcriptions" class="scrollable">
                    <div class="empty-state">음성 인식 결과를 기다리는 중...</div>
                </div>
            </div>
            
            <div class="card">
                <h2>🧠 LLM 평가 결과</h2>
                <div id="evaluations" class="scrollable">
                    <div class="empty-state">평가 결과를 기다리는 중...</div>
                </div>
            </div>
        </div>
        
        <div class="card stats-card">
            <h2>📊 화자별 통계</h2>
            <div id="speaker-stats" class="speaker-stats">
                <div class="empty-state">통계 데이터를 기다리는 중...</div>
            </div>
        </div>
    </div>

    <script>
        class MeetingDashboard {
            constructor() {
                this.ws = null;
                this.connectWebSocket();
                this.speakerColors = {
                    'speaker_0': '#ef4444',
                    'speaker_1': '#22c55e', 
                    'speaker_2': '#3b82f6',
                    'speaker_3': '#a855f7',
                    'speaker_4': '#06b6d4'
                };
            }
            
            connectWebSocket() {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                this.ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
                
                this.ws.onopen = () => {
                    console.log('웹소켓 연결됨');
                };
                
                this.ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    this.handleMessage(data);
                };
                
                this.ws.onclose = () => {
                    console.log('웹소켓 연결 끊김. 재연결 시도...');
                    setTimeout(() => this.connectWebSocket(), 3000);
                };
                
                this.ws.onerror = (error) => {
                    console.error('웹소켓 오류:', error);
                };
            }
            
            handleMessage(data) {
                if (data.type === 'live_update') {
                    this.updateTranscriptions(data.transcriptions);
                    this.updateEvaluations(data.evaluations);
                    this.updateSpeakerStats(data.speaker_stats);
                }
            }
            
            updateTranscriptions(transcriptions) {
                const container = document.getElementById('transcriptions');
                
                if (!transcriptions || transcriptions.length === 0) {
                    container.innerHTML = '<div class="empty-state">음성 인식 결과를 기다리는 중...</div>';
                    return;
                }
                
                container.innerHTML = transcriptions.map(t => `
                    <div class="transcription-item ${t.speaker_id.replace('_', '-')}">
                        <div class="speaker-label">${t.speaker_id}</div>
                        <div class="transcription-text">${t.text}</div>
                    </div>
                `).join('');
                
                container.scrollTop = container.scrollHeight;
            }
            
            updateEvaluations(evaluations) {
                const container = document.getElementById('evaluations');
                
                if (!evaluations || evaluations.length === 0) {
                    container.innerHTML = '<div class="empty-state">평가 결과를 기다리는 중...</div>';
                    return;
                }
                
                container.innerHTML = evaluations.map(e => `
                    <div class="transcription-item ${e.speaker_id.replace('_', '-')}">
                        <div class="speaker-label">${e.speaker_id}</div>
                        <div class="transcription-text">${e.text}</div>
                        <div class="evaluation-scores">
                            <span class="score">주제일치: ${e.topic_relevance}/10</span>
                            <span class="score">신규성: ${e.novelty}/10</span>
                        </div>
                    </div>
                `).join('');
                
                container.scrollTop = container.scrollHeight;
            }
            
            updateSpeakerStats(stats) {
                const container = document.getElementById('speaker-stats');
                
                if (!stats || Object.keys(stats).length === 0) {
                    container.innerHTML = '<div class="empty-state">통계 데이터를 기다리는 중...</div>';
                    return;
                }
                
                container.innerHTML = Object.entries(stats).map(([speakerId, stat]) => {
                    const color = this.speakerColors[speakerId] || '#666';
                    return `
                        <div class="speaker-stat" style="border-color: ${color}">
                            <h3 style="color: ${color}">${speakerId}</h3>
                            <div class="stat-value" style="color: ${color}">${stat.avg_topic_relevance}</div>
                            <div class="stat-label">평균 주제일치성</div>
                            <div class="stat-value" style="color: ${color}">${stat.avg_novelty}</div>
                            <div class="stat-label">평균 신규성</div>
                            <div class="stat-value" style="color: ${color}">${stat.contribution_ratio}%</div>
                            <div class="stat-label">기여도 (발화 비율)</div>
                            <div style="margin-top: 10px; font-size: 0.875rem; color: #666;">
                                총 ${stat.total_sentences}개 문장
                            </div>
                        </div>
                    `;
                }).join('');
            }
        }
        
        // 대시보드 초기화
        new MeetingDashboard();
    </script>
</body>
</html>
        """
    
    def start_server(self, host: str = "localhost", port: int = 8000):
        """웹 서버 시작"""
        print(f"🌐 웹 인터페이스 시작: http://{host}:{port}")
        uvicorn.run(self.app, host=host, port=port, log_level="info")
    
    def start_background_server(self, host: str = "localhost", port: int = 8000):
        """백그라운드에서 웹 서버 시작"""
        def run_server():
            uvicorn.run(self.app, host=host, port=port, log_level="error")
        
        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        print(f"🌐 웹 인터페이스 백그라운드 시작: http://{host}:{port}")
        return thread

def main():
    """테스트용 메인 함수"""
    from communication import CommunicationManager
    
    comm_manager = CommunicationManager()
    web_interface = WebInterface(comm_manager)
    web_interface.start_server()

if __name__ == "__main__":
    main() 