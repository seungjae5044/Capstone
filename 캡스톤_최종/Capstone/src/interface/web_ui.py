"""
웹 인터페이스 모듈 (FastAPI 백엔드)
"""
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from ..app import MeetingApp
from ..config.settings import WEB_SETTINGS, STORAGE_SETTINGS

class MeetingRequest(BaseModel):
    """회의 시작 요청 모델"""
    topic: str
    num_participants: int
    output_dir: Optional[str] = None

class WebUI:
    """웹 인터페이스 클래스"""
    
    def __init__(self):
        """웹 UI 초기화"""
        self.app = FastAPI(
            title="실시간 회의 평가 시스템",
            description="LLM 기반 실시간 회의 평가 및 요약 시스템",
            version="1.0.0",
        )
        self.meeting_app: Optional[MeetingApp] = None
        self.active_connections: Dict[str, WebSocket] = {}
        
        # 정적 파일 설정
        static_dir = Path(__file__).parent / "static"
        static_dir.mkdir(parents=True, exist_ok=True)
        self.app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        
        # 라우트 설정
        self._setup_routes()
    
    def _setup_routes(self):
        """API 라우트 설정"""
        
        @self.app.get("/", response_class=HTMLResponse)
        async def get_index():
            """메인 페이지"""
            return (Path(__file__).parent / "templates" / "index.html").read_text()
        
        @self.app.post("/api/meeting/start")
        async def start_meeting(request: MeetingRequest):
            """회의 시작"""
            if self.meeting_app and self.meeting_app.state.is_active:
                raise HTTPException(status_code=400, detail="이미 회의가 진행 중입니다.")
            
            try:
                output_dir = Path(request.output_dir) if request.output_dir else None
                self.meeting_app = MeetingApp(
                    topic=request.topic,
                    num_participants=request.num_participants,
                    output_dir=output_dir,
                )
                self.meeting_app.start()
                return {"status": "success", "message": "회의가 시작되었습니다."}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/api/meeting/stop")
        async def stop_meeting():
            """회의 종료"""
            if not self.meeting_app or not self.meeting_app.state.is_active:
                raise HTTPException(status_code=400, detail="진행 중인 회의가 없습니다.")
            
            try:
                self.meeting_app.stop()
                return {"status": "success", "message": "회의가 종료되었습니다."}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/meeting/status")
        async def get_meeting_status():
            """회의 상태 조회"""
            if not self.meeting_app:
                return {
                    "status": "inactive",
                    "message": "회의가 시작되지 않았습니다.",
                }
            
            state = self.meeting_app.state
            return {
                "status": "active" if state.is_active else "inactive",
                "topic": state.topic,
                "num_participants": state.num_participants,
                "start_time": state.start_time.isoformat(),
                "current_speaker": state.current_speaker,
                "evaluation_count": len(state.evaluation_results),
                "speaker_stats": state.speaker_stats,
                "has_summary": state.summary is not None,
            }
        
        @self.app.websocket("/ws/meeting")
        async def websocket_endpoint(websocket: WebSocket):
            """웹소켓 엔드포인트"""
            await websocket.accept()
            client_id = str(id(websocket))
            self.active_connections[client_id] = websocket
            
            try:
                while True:
                    if not self.meeting_app or not self.meeting_app.state.is_active:
                        await websocket.send_json({
                            "type": "status",
                            "data": {"status": "inactive"},
                        })
                        await asyncio.sleep(1)
                        continue
                    
                    # 실시간 상태 전송
                    state = self.meeting_app.state
                    await websocket.send_json({
                        "type": "status",
                        "data": {
                            "status": "active",
                            "current_speaker": state.current_speaker,
                            "evaluation_count": len(state.evaluation_results),
                            "speaker_stats": state.speaker_stats,
                        },
                    })
                    
                    # 최근 평가 결과 전송
                    if state.evaluation_results:
                        latest_result = state.evaluation_results[-1]
                        await websocket.send_json({
                            "type": "evaluation",
                            "data": {
                                "text": latest_result.text,
                                "speaker_id": latest_result.speaker_id,
                                "topic_relevance": latest_result.topic_relevance,
                                "novelty": latest_result.novelty,
                                "timestamp": latest_result.timestamp.isoformat(),
                            },
                        })
                    
                    await asyncio.sleep(1)
            
            except WebSocketDisconnect:
                del self.active_connections[client_id]
            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "data": {"message": str(e)},
                })
    
    def run(self, host: str = WEB_SETTINGS["host"], port: int = WEB_SETTINGS["port"]):
        """웹 서버 실행"""
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level="info",
        )

def main():
    """메인 함수"""
    ui = WebUI()
    ui.run()

if __name__ == "__main__":
    main() 