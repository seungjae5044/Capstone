"""
실시간 회의 평가 애플리케이션 모듈
"""
import logging
import asyncio
import time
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
from .llm.evaluator import GemmaEvaluator, EvaluationResult
from .llm.summarizer import GemmaSummarizer, MeetingSummary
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
    """실시간 회의 평가 애플리케이션"""

    def __init__(self):
        """앱 초기화"""
        self.logger = logging.getLogger(__name__)
        self.ui = TerminalUI()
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

        # 실시간 처리 관련
        self.processing_thread: Optional[threading.Thread] = None
        self.should_process = False
        self.realtime_mode = False
    
    def _init_components(self) -> None:
        """컴포넌트 초기화"""
        try:
            # 오디오 처리
            self.audio_stream = AudioStream(
                sample_rate=AUDIO_SETTINGS["sample_rate"],
                chunk_duration=AUDIO_SETTINGS["chunk_duration"],
                channels=AUDIO_SETTINGS["channels"],
                device=AUDIO_SETTINGS["device"],
                callback=self._audio_chunk_callback,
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

            # LLM 처리 (Gemma 기반)
            try:
                self.logger.info("GemmaEvaluator 초기화 중...")
                self.evaluator = GemmaEvaluator()
                self.logger.info("✅ GemmaEvaluator 초기화 완료")
            except Exception as e:
                self.logger.error(f"GemmaEvaluator 초기화 실패: {e}")
                self.logger.warning("LLM 평가 기능을 사용할 수 없습니다.")
                self.evaluator = None

            try:
                self.logger.info("GemmaSummarizer 초기화 중...")
                self.summarizer = GemmaSummarizer()
                self.logger.info("✅ GemmaSummarizer 초기화 완료")
            except Exception as e:
                self.logger.error(f"GemmaSummarizer 초기화 실패: {e}")
                self.logger.warning("요약 기능을 사용할 수 없습니다.")
                self.summarizer = None

            self.logger.info("모든 컴포넌트 초기화 완료")

        except Exception as e:
            self.logger.error(f"컴포넌트 초기화 실패: {e}")
            raise

    def _audio_chunk_callback(self, audio_chunk: np.ndarray) -> None:
        """실시간 오디오 청크 콜백"""
        if self.realtime_mode and self.state.is_active:
            # 실시간 모드에서만 처리
            try:
                # 백그라운드에서 처리하도록 큐에 추가
                if hasattr(self, 'processing_queue'):
                    self.processing_queue.put(audio_chunk.copy())
            except Exception as e:
                self.logger.error(f"오디오 콜백 처리 중 오류: {e}")

    def _process_realtime_audio(self) -> None:
        """실시간 오디오 처리 스레드"""
        import queue

        self.processing_queue: queue.Queue = queue.Queue()

        while self.should_process:
            try:
                # 큐에서 오디오 청크 가져오기
                if not self.processing_queue.empty():
                    audio_chunk = self.processing_queue.get_nowait()

                    # 화자 분리 및 STT 처리
                    try:
                        # Diart로 화자 분리
                        segments = self.diart_processor.process_audio_chunk(audio_chunk)

                        for segment in segments:
                            # Whisper로 텍스트 변환
                            text = self.whisper_processor.transcribe_audio_chunk(
                                segment['audio']
                            )

                            if text.strip():
                                # 평가
                                if self.evaluator is None:
                                    self.logger.warning("LLM 평가기가 초기화되지 않았습니다. 기본값 사용")
                                    from datetime import datetime
                                    from .llm.evaluator import EvaluationResult
                                    evaluation = EvaluationResult(
                                        text=text,
                                        speaker_id=segment['speaker_id'],
                                        topic_relevance=5.0,
                                        novelty=5.0,
                                        timestamp=datetime.now(),
                                        contribution_ratio=0.0
                                    )
                                else:
                                    evaluation = self.evaluator.evaluate(
                                        text=text,
                                        speaker_id=segment['speaker_id'],
                                        topic=self.state.topic
                                    )

                                # 상태 업데이트
                                self.state.evaluation_results.append(evaluation)
                                if self.evaluator:
                                    self.state.speaker_stats = self.evaluator.get_speaker_stats()

                                # UI 업데이트 (비동기로)
                                asyncio.run_coroutine_threadsafe(
                                    self.ui.update_realtime_display(evaluation),
                                    self.event_loop
                                )

                    except Exception as e:
                        self.logger.error(f"실시간 처리 중 오류: {e}")

                time.sleep(0.1)  # CPU 사용량 조절

            except queue.Empty:
                time.sleep(0.1)
            except Exception as e:
                self.logger.error(f"실시간 처리 스레드 오류: {e}")

    
    async def run(self):
        """앱 실행"""
        try:
            self.event_loop = asyncio.get_event_loop()

            # 메인 루프
            while True:
                # 사용자 입력 처리
                command = await self.ui.get_command()

                if command == "start_realtime":
                    # 실시간 회의 시작
                    await self._start_realtime_meeting()

                elif command == "stop_realtime":
                    # 실시간 회의 중지
                    await self._stop_realtime_meeting()

                elif command == "process_file":
                    # 오디오 파일 처리
                    await self._process_audio_file()

                elif command == "summary":
                    # 회의 요약 생성
                    await self._generate_summary()

                elif command == "stats":
                    # 통계 표시
                    await self._show_stats()

                elif command == "exit":
                    break

                else:
                    await self.ui.show_message("잘못된 명령입니다. 사용 가능한 명령: start_realtime, stop_realtime, process_file, summary, stats, exit")

        except Exception as e:
            self.logger.error(f"앱 실행 중 오류 발생: {str(e)}")
            await self.ui.show_error(str(e))
        finally:
            # 리소스 정리
            await self._cleanup()

    async def _start_realtime_meeting(self):
        """실시간 회의 시작"""
        if self.state.is_active:
            await self.ui.show_message("회의가 이미 진행 중입니다.")
            return

        # 회의 정보 입력
        self.state.topic = await self.ui.get_topic()
        self.state.num_participants = await self.ui.get_num_participants()
        self.state.start_time = datetime.now()
        self.state.is_active = True
        self.realtime_mode = True

        # 상태 초기화
        self.state.evaluation_results = []
        self.state.speaker_stats = {}
        self.state.summary = None

        # 실시간 처리 시작
        self.should_process = True
        self.processing_thread = threading.Thread(target=self._process_realtime_audio)
        self.processing_thread.daemon = True
        self.processing_thread.start()

        # 오디오 스트림 시작
        self.audio_stream.start()

        await self.ui.show_message(f"실시간 회의가 시작되었습니다. 주제: {self.state.topic}")

    async def _stop_realtime_meeting(self):
        """실시간 회의 중지"""
        if not self.state.is_active:
            await self.ui.show_message("진행 중인 회의가 없습니다.")
            return

        # 실시간 처리 중지
        self.should_process = False
        self.realtime_mode = False

        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)

        # 오디오 스트림 중지
        self.audio_stream.stop()

        self.state.is_active = False

        await self.ui.show_message("실시간 회의가 중지되었습니다.")

    async def _process_audio_file(self):
        """오디오 파일 처리"""
        file_path = await self.ui.get_audio_file()
        if not file_path:
            return

        await self.ui.show_message("오디오 파일 처리 중...")

        try:
            # 파일에서 오디오 로드
            audio_data = self.audio_processor.load_audio(file_path)

            # 화자 분리
            segments = self.diart_processor.process_audio(audio_data)

            # 각 세그먼트 처리
            for segment in segments:
                # STT
                text = self.whisper_processor.transcribe_audio_chunk(segment['audio'])

                if text.strip():
                    # 평가
                    evaluation = self.evaluator.evaluate(
                        text=text,
                        speaker_id=segment['speaker_id'],
                        topic=self.state.topic or "일반 토론"
                    )

                    self.state.evaluation_results.append(evaluation)

                    await self.ui.show_message(
                        f"화자 {segment['speaker_id']}: {text[:50]}... "
                        f"(주제일치: {evaluation.topic_relevance:.1f}, 신규성: {evaluation.novelty:.1f})"
                    )

            # 결과 저장
            await self._save_results()

            await self.ui.show_message("오디오 파일 처리가 완료되었습니다.")

        except Exception as e:
            self.logger.error(f"파일 처리 중 오류: {e}")
            await self.ui.show_error(f"파일 처리 실패: {str(e)}")

    async def _generate_summary(self):
        """회의 요약 생성"""
        if not self.state.evaluation_results:
            await self.ui.show_message("평가 결과가 없습니다.")
            return

        await self.ui.show_message("회의 요약 생성 중...")

        try:
            # 요약 생성
            if self.summarizer is None:
                await self.ui.show_message("요약기가 초기화되지 않았습니다.")
                return

            summary = self.summarizer.summarize_meeting(
                topic=self.state.topic,
                num_participants=self.state.num_participants,
                duration=(datetime.now() - self.state.start_time).total_seconds(),
                evaluation_results=self.state.evaluation_results,
                speaker_stats=self.state.speaker_stats
            )

            self.state.summary = summary

            # 요약 저장
            await self._save_summary()

            # 요약 표시
            await self.ui.show_summary(summary)

        except Exception as e:
            self.logger.error(f"요약 생성 중 오류: {e}")
            await self.ui.show_error(f"요약 생성 실패: {str(e)}")

    async def _show_stats(self):
        """통계 표시"""
        if not self.state.evaluation_results:
            await self.ui.show_message("평가 결과가 없습니다.")
            return

        # 통계 계산
        if self.evaluator is None:
            await self.ui.show_message("평가기가 초기화되지 않아 통계를 표시할 수 없습니다.")
            return

        speaker_stats = self.evaluator.get_speaker_stats()
        performance_stats = self.evaluator.get_performance_stats()

        await self.ui.show_stats({
            "speaker_stats": speaker_stats,
            "performance_stats": performance_stats
        })

    async def _save_results(self):
        """결과 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"evaluation_{timestamp}.json"

        results_data = {
            "topic": self.state.topic,
            "timestamp": timestamp,
            "num_participants": self.state.num_participants,
            "duration": (datetime.now() - self.state.start_time).total_seconds(),
            "results": [
                {
                    "speaker_id": r.speaker_id,
                    "text": r.text,
                    "topic_relevance": r.topic_relevance,
                    "novelty": r.novelty,
                    "timestamp": r.timestamp.isoformat(),
                    "contribution_ratio": r.contribution_ratio
                }
                for r in self.state.evaluation_results
            ]
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)

        self.logger.info(f"평가 결과 저장됨: {output_file}")

    async def _save_summary(self):
        """요약 저장"""
        if not self.state.summary:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_dir = STORAGE_SETTINGS["summaries_dir"]
        Path(summary_dir).mkdir(parents=True, exist_ok=True)
        summary_file = Path(summary_dir) / f"summary_{timestamp}.json"

        summary_data = {
            "topic": self.state.summary.topic,
            "participants": self.state.summary.participants,
            "duration": self.state.summary.duration,
            "summary": self.state.summary.summary,
            "key_points": self.state.summary.key_points,
            "action_items": self.state.summary.action_items,
            "speaker_summaries": self.state.summary.speaker_summaries,
            "timestamp": self.state.summary.timestamp.isoformat(),
        }

        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)

        self.logger.info(f"회의 요약 저장됨: {summary_file}")

    async def _cleanup(self):
        """리소스 정리"""
        try:
            self.should_process = False
            self.realtime_mode = False

            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=2.0)

            if hasattr(self, 'audio_stream'):
                self.audio_stream.stop()

            self.logger.info("리소스 정리 완료")

        except Exception as e:
            self.logger.error(f"리소스 정리 중 오류: {e}")

def main():
    """메인 함수"""
    app = MeetingApp()
    asyncio.run(app.run())

if __name__ == "__main__":
    main() 