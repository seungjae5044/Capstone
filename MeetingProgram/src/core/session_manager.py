"""
회의 세션 관리자
실시간 오디오 처리, STT, 평가를 통합 관리
"""
import logging
import asyncio
from datetime import datetime
from typing import Dict, Optional, Any
import uuid
from dataclasses import dataclass, asdict

from src.audio.audio_processor import AudioProcessor
from src.stt.whisper_processor import get_global_whisper_processor
from src.stt.diart_processor import get_global_diart_processor
from src.llm.evaluator import get_global_evaluator
from src.api.web_app import broadcast_transcription, broadcast_evaluation, broadcast_stats_update

logger = logging.getLogger(__name__)

@dataclass
class SessionConfig:
    """세션 설정"""
    session_id: str
    topic: str
    participants: int
    start_time: datetime
    is_active: bool = False
    mode: str = "realtime"  # "realtime" or "file"
    audio_file_path: Optional[str] = None

class SessionManager:
    """회의 세션 관리자"""

    def __init__(self):
        self.current_session: Optional[SessionConfig] = None
        self.audio_processor = AudioProcessor()
        self.whisper_processor = get_global_whisper_processor()
        self.diart_processor = get_global_diart_processor()
        self.evaluator = get_global_evaluator()

        # 처리 상태
        self.is_processing = False
        self.processing_task: Optional[asyncio.Task] = None

        logger.info("SessionManager 초기화 완료")

    async def start_session(self, topic: str, participants: int, mode: str = "realtime",
                          audio_file_path: Optional[str] = None) -> str:
        """새 회의 세션 시작"""
        if self.current_session and self.current_session.is_active:
            raise RuntimeError("이미 활성 세션이 있습니다")

        # 세션 설정 생성
        session_id = str(uuid.uuid4())[:8]
        self.current_session = SessionConfig(
            session_id=session_id,
            topic=topic,
            participants=participants,
            start_time=datetime.now(),
            is_active=True,
            mode=mode,
            audio_file_path=audio_file_path
        )

        try:
            # 평가기 초기화
            if not self.evaluator.initialize(topic):
                raise RuntimeError("평가기 초기화 실패")

            # STT 모델들 초기화
            if not self.whisper_processor.initialize():
                raise RuntimeError("Whisper 초기화 실패")

            if not self.diart_processor.initialize():
                logger.warning("Diart 초기화 실패 - 화자 분리 없이 진행")

            # 모드에 따른 처리 시작
            if mode == "realtime":
                await self._start_realtime_processing()
            elif mode == "file" and audio_file_path:
                await self._start_file_processing(audio_file_path)
            else:
                raise ValueError("잘못된 모드 또는 파일 경로")

            logger.info(f"✅ 세션 시작: {session_id} (주제: {topic})")
            return session_id

        except Exception as e:
            logger.error(f"❌ 세션 시작 실패: {e}")
            if self.current_session:
                self.current_session.is_active = False
            raise

    async def stop_session(self, session_id: str):
        """회의 세션 중지"""
        if not self.current_session or self.current_session.session_id != session_id:
            raise ValueError("유효하지 않은 세션 ID")

        try:
            # 처리 중지
            self.is_processing = False
            if self.processing_task:
                self.processing_task.cancel()
                try:
                    await self.processing_task
                except asyncio.CancelledError:
                    pass

            # 오디오 처리 중지
            if self.audio_processor.is_recording:
                self.audio_processor.stop_recording()

            # 세션 상태 업데이트
            self.current_session.is_active = False

            logger.info(f"✅ 세션 중지: {session_id}")

        except Exception as e:
            logger.error(f"❌ 세션 중지 실패: {e}")
            raise

    async def _start_realtime_processing(self):
        """실시간 처리 시작"""
        try:
            # 오디오 콜백 설정
            self.audio_processor.set_chunk_callback(self._on_audio_chunk)

            # 오디오 녹음 시작
            if not self.audio_processor.start_recording():
                raise RuntimeError("오디오 녹음 시작 실패")

            self.is_processing = True
            logger.info("🎤 실시간 오디오 처리 시작")

        except Exception as e:
            logger.error(f"실시간 처리 시작 실패: {e}")
            raise

    async def _start_file_processing(self, file_path: str):
        """파일 기반 처리 시작"""
        try:
            self.is_processing = True

            # 비동기 파일 처리 태스크 시작
            self.processing_task = asyncio.create_task(
                self._process_audio_file(file_path)
            )

            logger.info(f"📁 파일 처리 시작: {file_path}")

        except Exception as e:
            logger.error(f"파일 처리 시작 실패: {e}")
            raise

    async def _process_audio_file(self, file_path: str):
        """오디오 파일 처리"""
        try:
            from src.audio.audio_processor import FileAudioProcessor
            file_processor = FileAudioProcessor()

            # 파일을 청크 단위로 처리
            def chunk_callback(audio_chunk, timestamp):
                if self.is_processing:
                    asyncio.create_task(self._process_audio_chunk_async(audio_chunk, timestamp))

            file_processor.process_file(file_path, chunk_callback)

        except Exception as e:
            logger.error(f"파일 처리 실패: {e}")

    def _on_audio_chunk(self, audio_chunk, timestamp):
        """오디오 청크 콜백 (실시간)"""
        if self.is_processing:
            # 비동기 처리를 위해 태스크 생성
            asyncio.create_task(self._process_audio_chunk_async(audio_chunk, timestamp))

    async def _process_audio_chunk_async(self, audio_chunk, timestamp):
        """오디오 청크 비동기 처리"""
        try:
            # 화자 분리
            speaker_segments = self.diart_processor.process_audio_chunk(audio_chunk)

            if not speaker_segments:
                # 화자 분리 실패 시 전체를 하나의 세그먼트로 처리
                speaker_segments = [{
                    "speaker_id": "speaker_0",
                    "audio_data": audio_chunk,
                    "start_time": 0.0,
                    "end_time": len(audio_chunk) / 16000,
                    "confidence": 0.5
                }]

            # 각 세그먼트 처리
            for segment in speaker_segments:
                if segment["audio_data"] is not None:
                    await self._process_speaker_segment(segment)

        except Exception as e:
            logger.error(f"오디오 청크 처리 실패: {e}")

    async def _process_speaker_segment(self, segment):
        """화자 세그먼트 처리 (STT + 평가)"""
        try:
            # STT 처리
            stt_result = self.whisper_processor.transcribe_audio_chunk(segment["audio_data"])

            if stt_result["text"].strip():
                text = stt_result["text"].strip()
                speaker_id = segment["speaker_id"]

                # 웹소켓으로 발언 브로드캐스트
                await broadcast_transcription(text, speaker_id)

                # LLM 평가
                evaluation_result = await self.evaluator.evaluate_statement_async(
                    text, speaker_id
                )

                # 웹소켓으로 평가 결과 브로드캐스트
                await broadcast_evaluation(evaluation_result)

                # 통계 업데이트 브로드캐스트
                await broadcast_stats_update()

                logger.info(f"처리 완료: {speaker_id} - '{text[:30]}...' "
                           f"(주제:{evaluation_result.topic_relevance:.1f}, "
                           f"신규성:{evaluation_result.novelty:.1f})")

        except Exception as e:
            logger.error(f"화자 세그먼트 처리 실패: {e}")

    async def get_current_status(self) -> Dict[str, Any]:
        """현재 상태 반환"""
        if not self.current_session:
            return {"session_active": False}

        # 전체 통계
        overall_stats = self.evaluator.get_overall_statistics()
        speaker_stats = {k: v.to_dict() for k, v in self.evaluator.get_speaker_statistics().items()}

        return {
            "session_active": self.current_session.is_active,
            "session_config": asdict(self.current_session),
            "is_processing": self.is_processing,
            "overall_stats": overall_stats,
            "speaker_stats": speaker_stats,
            "audio_stats": self.audio_processor.get_audio_stats()
        }

    def cleanup(self):
        """리소스 정리"""
        try:
            # 처리 중지
            self.is_processing = False

            # 오디오 처리 중지
            if self.audio_processor.is_recording:
                self.audio_processor.stop_recording()

            # 세션 상태 초기화
            if self.current_session:
                self.current_session.is_active = False

            logger.info("SessionManager 리소스 정리 완료")

        except Exception as e:
            logger.error(f"리소스 정리 실패: {e}")

    def __del__(self):
        """소멸자"""
        self.cleanup()