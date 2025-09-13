"""
WebSocket 브로드캐스트 관리자
순환 import 문제 해결을 위해 분리된 모듈
"""
import logging
from typing import List, Dict, Any
from fastapi import WebSocket
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class WebSocketManager:
    """WebSocket 연결 및 브로드캐스트 관리"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket 연결 추가: {len(self.active_connections)}개 활성")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"WebSocket 연결 해제: {len(self.active_connections)}개 활성")

    async def broadcast(self, message: dict):
        """모든 연결에 메시지 브로드캐스트"""
        if not self.active_connections:
            return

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

# 전역 인스턴스
_global_websocket_manager = WebSocketManager()

def get_websocket_manager() -> WebSocketManager:
    """전역 WebSocket 매니저 반환"""
    return _global_websocket_manager

# 편의 함수들
async def broadcast_transcription(text: str, speaker_id: str):
    """발언 브로드캐스트"""
    manager = get_websocket_manager()
    await manager.broadcast({
        "type": "transcription",
        "text": text,
        "speaker_id": speaker_id,
        "timestamp": datetime.now().isoformat()
    })

async def broadcast_evaluation(evaluation_result):
    """평가 결과 브로드캐스트"""
    manager = get_websocket_manager()
    await manager.broadcast({
        "type": "evaluation",
        "topic_relevance": evaluation_result.topic_relevance,
        "novelty": evaluation_result.novelty,
        "speaker_id": evaluation_result.speaker_id,
        "timestamp": evaluation_result.timestamp.isoformat()
    })

async def broadcast_stats_update(overall_stats: Dict[str, Any] = None, speaker_stats: Dict[str, Any] = None):
    """통계 업데이트 브로드캐스트"""
    manager = get_websocket_manager()
    await manager.broadcast({
        "type": "stats_update",
        "overall_stats": overall_stats or {},
        "speaker_stats": speaker_stats or {}
    })

async def broadcast_session_status(is_active: bool, session_id: str = None, **kwargs):
    """세션 상태 브로드캐스트"""
    manager = get_websocket_manager()
    message = {
        "type": "session_status",
        "is_active": is_active,
        "session_id": session_id,
        **kwargs
    }
    await manager.broadcast(message)