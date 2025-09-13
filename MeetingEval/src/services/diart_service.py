"""
Diart 화자 분리 서비스 레이어
"""
import time
import logging
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from pyannote.core import Annotation, Segment, SlidingWindowFeature, SlidingWindow

from ..config.settings import DIART_SETTINGS

class DiartService:
    """Diart 화자 분리 서비스 클래스"""

    def __init__(self):
        """서비스 초기화"""
        self.logger = logging.getLogger(__name__)

        # Diart 설정
        self.config = SpeakerDiarizationConfig(
            duration=DIART_SETTINGS["duration"],
            step=DIART_SETTINGS["step"],
            latency=DIART_SETTINGS["latency"],
            tau_active=DIART_SETTINGS["tau_active"],
            rho_update=DIART_SETTINGS["rho_update"],
            delta_new=DIART_SETTINGS["delta_new"],
            device=DIART_SETTINGS["device"],
        )

        # 모델 및 상태
        self.model = None
        self.is_initialized = False

        # 성능 측정
        self.processing_times: List[float] = []
        self.total_audio_processed: float = 0.0

        # 초기화
        self._initialize()

    def _initialize(self) -> None:
        """모델 초기화"""
        try:
            self.logger.info("Diart 모델 초기화 중...")
            self.model = SpeakerDiarization(self.config)
            self.is_initialized = True
            self.logger.info("Diart 모델 초기화 완료")
        except Exception as e:
            self.logger.error(f"Diart 모델 초기화 실패: {e}")
            raise

    def process_audio_chunk(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> List[Dict[str, Any]]:
        """
        오디오 청크에서 화자 분리 수행 (실시간용)

        Args:
            audio_chunk: 오디오 청크 데이터
            sample_rate: 샘플링 레이트

        Returns:
            세그먼트 리스트 [{"speaker_id": int, "start": float, "end": float, "audio": np.ndarray}, ...]
        """
        if not self.is_initialized:
            raise RuntimeError("Diart 서비스가 초기화되지 않았습니다")

        start_time = time.time()

        try:
            # float32로 변환
            audio_chunk = audio_chunk.astype(np.float32)

            # 무음 체크
            if np.max(np.abs(audio_chunk)) < 0.01:
                return []

            # SlidingWindowFeature 생성
            window = SlidingWindow(
                duration=self.config.duration,
                step=self.config.step,
                start=0.0,
            )
            features = SlidingWindowFeature(audio_chunk.reshape(1, -1), window)

            # 화자 분리 수행
            diarization = self.model(features)

            # 세그먼트 추출
            segments = []
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                speaker_id = int(speaker.split("speaker")[1])

                # 해당 세그먼트의 오디오 추출
                start_sample = int(segment.start * sample_rate)
                end_sample = int(segment.end * sample_rate)
                segment_audio = audio_chunk[start_sample:end_sample]

                segments.append({
                    "speaker_id": speaker_id,
                    "start": segment.start,
                    "end": segment.end,
                    "audio": segment_audio,
                    "confidence": getattr(track, 'confidence', None)
                })

            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_audio_processed += len(audio_chunk) / sample_rate

            return segments

        except Exception as e:
            self.logger.error(f"오디오 청크 처리 중 오류: {e}")
            return []

    def process_audio_file(self, audio: np.ndarray, sample_rate: int = 16000) -> Tuple[Annotation, Dict[str, Any]]:
        """
        전체 오디오 파일에서 화자 분리 수행

        Args:
            audio: 전체 오디오 데이터
            sample_rate: 샘플링 레이트

        Returns:
            (화자 분리 결과, 메타데이터) 튜플
        """
        if not self.is_initialized:
            raise RuntimeError("Diart 서비스가 초기화되지 않았습니다")

        start_time = time.time()

        try:
            # float32로 변환
            audio = audio.astype(np.float32)

            # 무음 체크
            if np.max(np.abs(audio)) < 0.01:
                return Annotation(), {"error": "무음"}

            # SlidingWindowFeature 생성
            window = SlidingWindow(
                duration=self.config.duration,
                step=self.config.step,
                start=0.0,
            )
            features = SlidingWindowFeature(audio.reshape(1, -1), window)

            # 화자 분리 수행
            diarization = self.model(features)

            # 메타데이터 생성
            metadata = {
                "num_speakers": len(diarization.labels()),
                "duration": len(audio) / sample_rate,
                "segments": [],
            }

            # 세그먼트 정보 추출
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                metadata["segments"].append({
                    "start": segment.start,
                    "end": segment.end,
                    "speaker": int(speaker.split("speaker")[1]),
                    "confidence": getattr(track, 'confidence', None),
                })

            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_audio_processed += len(audio) / sample_rate

            return diarization, metadata

        except Exception as e:
            self.logger.error(f"오디오 파일 처리 중 오류: {e}")
            return Annotation(), {"error": str(e)}

    def get_speaker_segments(
        self,
        diarization: Annotation,
        min_duration: float = 0.5
    ) -> List[Tuple[int, Segment]]:
        """
        화자별 세그먼트 추출

        Args:
            diarization: 화자 분리 결과
            min_duration: 최소 세그먼트 길이 (초)

        Returns:
            [(화자 ID, 세그먼트), ...] 리스트
        """
        segments = []

        try:
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                if segment.duration >= min_duration:
                    speaker_id = int(speaker.split("speaker")[1])
                    segments.append((speaker_id, segment))
        except Exception as e:
            self.logger.error(f"세그먼트 추출 중 오류: {e}")

        return segments

    def get_speaker_stats(self, diarization: Annotation) -> Dict[int, Dict[str, float]]:
        """
        화자별 통계 계산

        Args:
            diarization: 화자 분리 결과

        Returns:
            {화자 ID: {통계 항목: 값}} 딕셔너리
        """
        stats = {}

        try:
            for speaker in diarization.labels():
                speaker_id = int(speaker.split("speaker")[1])
                duration = diarization.label_duration(speaker)
                num_segments = len(list(diarization.label_timeline(speaker)))

                stats[speaker_id] = {
                    "total_duration": duration,
                    "num_segments": num_segments,
                    "avg_segment_duration": duration / num_segments if num_segments > 0 else 0.0,
                }
        except Exception as e:
            self.logger.error(f"화자 통계 계산 중 오류: {e}")

        return stats

    def get_performance_stats(self) -> Dict[str, float]:
        """
        성능 통계 계산

        Returns:
            성능 통계 딕셔너리
        """
        if not self.processing_times:
            return {
                "avg_processing_time": 0.0,
                "min_processing_time": 0.0,
                "max_processing_time": 0.0,
                "real_time_factor": 0.0,
                "total_audio_processed": 0.0,
            }

        try:
            avg_time = np.mean(self.processing_times[-10:])  # 최근 10개 평균
            min_time = np.min(self.processing_times)
            max_time = np.max(self.processing_times)

            # Real-time factor 계산
            if len(self.processing_times) > 0:
                last_audio_length = self.total_audio_processed / len(self.processing_times)
                rtf = avg_time / last_audio_length if last_audio_length > 0 else 0.0
            else:
                rtf = 0.0

            return {
                "avg_processing_time": avg_time,
                "min_processing_time": min_time,
                "max_processing_time": max_time,
                "real_time_factor": rtf,
                "total_audio_processed": self.total_audio_processed,
            }
        except Exception as e:
            self.logger.error(f"성능 통계 계산 중 오류: {e}")
            return {
                "avg_processing_time": 0.0,
                "min_processing_time": 0.0,
                "max_processing_time": 0.0,
                "real_time_factor": 0.0,
                "total_audio_processed": 0.0,
            }

    def reset(self) -> None:
        """상태 초기화"""
        self.processing_times.clear()
        self.total_audio_processed = 0.0
        self.logger.info("Diart 서비스 상태 초기화 완료")