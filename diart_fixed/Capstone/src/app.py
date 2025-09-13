"""
메인 애플리케이션 모듈
"""
import logging
import asyncio
import aiohttp
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json
import threading
from dataclasses import dataclass
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
import numpy as np

from .audio.audio_stream import AudioStream
from .audio.audio_processor import AudioProcessor
from .stt.whisper_processor import WhisperProcessor
from .stt.diart_processor import DiartProcessor
from .llm.evaluator import LocalLLMEvaluator, EvaluationResult
from .llm.summarizer import MeetingSummarizer, MeetingSummary
from .config.settings import (
    AUDIO_SETTINGS,
    WHISPER_SETTINGS,
    DIART_SETTINGS,
    LLM_SETTINGS,
    STORAGE_SETTINGS,
)
from .interface.terminal_ui import TerminalUI

logger = logging.getLogger(__name__)

@dataclass
class MeetingState:
    """회의 상태 데이터 클래스"""
    topic: str
    num_participants: int
    start_time: datetime
    is_active: bool
    current_speaker: Optional[int]
    evaluation_results: List[EvaluationResult]
    speaker_stats: Dict[int, Dict[str, float]]
    summary: Optional[MeetingSummary]

class MeetingApp:
    """회의 평가 애플리케이션"""
    
    def __init__(self):
        """앱 초기화"""
        self.diart_url = "http://127.0.0.1:8000"
        self.llm_url = "http://127.0.0.1:8001"
        self.ui = TerminalUI()
        self.current_topic = ""
        self.evaluation_results: List[Dict] = []
        self.console = Console()
        self.state = MeetingState(
            topic="",
            num_participants=0,
            start_time=datetime.now(),
            is_active=False,
            current_speaker=None,
            evaluation_results=[],
            speaker_stats={},
            summary=None,
        )
        
        # 출력 디렉토리 설정
        self.output_dir = STORAGE_SETTINGS["evaluations_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 컴포넌트 초기화
        self._init_components()
        
        # 처리 스레드
        self.processing_thread: Optional[threading.Thread] = None
        self.should_process = False
    
    def _init_components(self) -> None:
        """컴포넌트 초기화"""
        # 오디오 처리
        self.audio_stream = AudioStream(
            sample_rate=AUDIO_SETTINGS["sample_rate"],
            chunk_duration=AUDIO_SETTINGS["chunk_duration"],
            channels=AUDIO_SETTINGS["channels"],
            device=AUDIO_SETTINGS["device"],
        )
        self.audio_processor = AudioProcessor(
            sample_rate=AUDIO_SETTINGS["sample_rate"],
            chunk_duration=AUDIO_SETTINGS["chunk_duration"],
        )
        
        # STT 처리
        self.whisper_processor = WhisperProcessor(
            model_size=WHISPER_SETTINGS["model_size"],
            device=WHISPER_SETTINGS["device"],
            compute_type=WHISPER_SETTINGS["compute_type"],
            language=WHISPER_SETTINGS["language"],
        )
        self.diart_processor = DiartProcessor(
            duration=DIART_SETTINGS["duration"],
            step=DIART_SETTINGS["step"],
            latency=DIART_SETTINGS["latency"],
            tau_active=DIART_SETTINGS["tau_active"],
            rho_update=DIART_SETTINGS["rho_update"],
            delta_new=DIART_SETTINGS["delta_new"],
            device=DIART_SETTINGS["device"],
        )
        
        # LLM 처리
        self.evaluator = LocalLLMEvaluator()
        self.summarizer = MeetingSummarizer(
            model=LLM_SETTINGS["model"],
            temperature=LLM_SETTINGS["temperature"],
            max_tokens=LLM_SETTINGS["max_tokens"],
        )
    
    async def process_audio_file(self, file_path: str) -> List[Dict]:
        """오디오 파일 처리"""
        try:
            async with aiohttp.ClientSession() as session:
                # 파일 업로드
                with open(file_path, 'rb') as f:
                    data = aiohttp.FormData()
                    data.add_field('file',
                                 f,
                                 filename=Path(file_path).name,
                                 content_type='audio/wav')
                    
                    async with session.post(f"{self.diart_url}/process-audio",
                                          data=data) as response:
                        if response.status != 200:
                            raise Exception(f"오디오 처리 실패: {await response.text()}")
                        
                        result = await response.json()
                        if result["status"] != "success":
                            raise Exception(f"오디오 처리 실패: {result['message']}")
                        
                        return result["segments"]
                        
        except Exception as e:
            logger.error(f"오디오 파일 처리 중 오류 발생: {str(e)}")
            raise
    
    async def evaluate_segment(self, segment: Dict) -> Dict:
        """세그먼트 평가"""
        try:
            async with aiohttp.ClientSession() as session:
                # 평가 요청
                async with session.post(
                    f"{self.llm_url}/evaluate",
                    json={
                        "text": segment["text"],
                        "speaker_id": segment["speaker_id"],
                        "topic": self.current_topic
                    }
                ) as response:
                    if response.status != 200:
                        raise Exception(f"평가 실패: {await response.text()}")
                    
                    return await response.json()
                    
        except Exception as e:
            logger.error(f"세그먼트 평가 중 오류 발생: {str(e)}")
            raise
    
    async def get_evaluation_stats(self) -> Dict:
        """평가 통계 조회"""
        try:
            async with aiohttp.ClientSession() as session:
                # 화자별 통계
                async with session.get(f"{self.llm_url}/speaker-stats") as response:
                    if response.status != 200:
                        raise Exception(f"통계 조회 실패: {await response.text()}")
                    speaker_stats = await response.json()
                
                # 전체 성능 통계
                async with session.get(f"{self.llm_url}/performance-stats") as response:
                    if response.status != 200:
                        raise Exception(f"통계 조회 실패: {await response.text()}")
                    performance_stats = await response.json()
                
                return {
                    "speaker_stats": speaker_stats,
                    "performance_stats": performance_stats
                }
                
        except Exception as e:
            logger.error(f"통계 조회 중 오류 발생: {str(e)}")
            raise
    
    async def run(self):
        """앱 실행"""
        try:
            # 서비스 상태 확인
            async with aiohttp.ClientSession() as session:
                try:
                    async with session.get(f"{self.diart_url}/docs") as response:
                        if response.status != 200:
                            raise Exception("Diart 서비스가 실행되지 않았습니다.")
                except:
                    raise Exception("Diart 서비스가 실행되지 않았습니다.")
                
                try:
                    async with session.get(f"{self.llm_url}/docs") as response:
                        if response.status != 200:
                            raise Exception("LLM 서비스가 실행되지 않았습니다.")
                except:
                    raise Exception("LLM 서비스가 실행되지 않았습니다.")
            
            # 메인 루프
            while True:
                # 사용자 입력 처리
                command = await self.ui.get_command()
                
                if command == "start":
                    # 회의 시작
                    self.current_topic = await self.ui.get_topic()
                    self.evaluation_results = []
                    await self.ui.show_message("회의가 시작되었습니다.")
                    
                elif command == "process":
                    # 오디오 파일 처리
                    file_path = await self.ui.get_audio_file()
                    if not file_path:
                        continue
                    
                    await self.ui.show_message("오디오 처리 중...")
                    segments = await self.process_audio_file(file_path)
                    
                    # 각 세그먼트 평가
                    for segment in segments:
                        await self.ui.show_message(f"화자 {segment['speaker_id']}의 발언 평가 중...")
                        evaluation = await self.evaluate_segment(segment)
                        self.evaluation_results.append(evaluation)
                    
                    # 결과 저장
                    output_dir = Path(STORAGE_SETTINGS["evaluations_dir"])
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_file = output_dir / f"evaluation_{timestamp}.json"
                    
                    with open(output_file, "w", encoding="utf-8") as f:
                        json.dump({
                            "topic": self.current_topic,
                            "timestamp": timestamp,
                            "results": self.evaluation_results
                        }, f, ensure_ascii=False, indent=2)
                    
                    # 통계 표시
                    stats = await self.get_evaluation_stats()
                    await self.ui.show_stats(stats)
                    
                elif command == "summary":
                    # 회의 요약
                    if not self.evaluation_results:
                        await self.ui.show_message("평가 결과가 없습니다.")
                        continue
                    
                    await self.ui.show_message("회의 요약 생성 중...")
                    summary = await self.summarizer.summarize(
                        self.current_topic,
                        self.evaluation_results
                    )
                    
                    # 요약 저장
                    summary_file = output_dir / f"summary_{timestamp}.txt"
                    with open(summary_file, "w", encoding="utf-8") as f:
                        f.write(summary.text)
                    
                    await self.ui.show_summary(summary)
                    
                elif command == "exit":
                    break
                    
                else:
                    await self.ui.show_message("잘못된 명령입니다.")
            
        except Exception as e:
            logger.error(f"앱 실행 중 오류 발생: {str(e)}")
            await self.ui.show_error(str(e))
        finally:
            # 리소스 정리
            if hasattr(self, 'audio_stream'):
                self.audio_stream.close()

if __name__ == "__main__":
    app = MeetingApp()
    asyncio.run(app.run()) 