"""
Diart 기반 화자 분리 처리 모듈
Apple Silicon MacBook Air M1 최적화
"""
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple, Iterator
import torch
import tempfile
import wave
from pathlib import Path
import time

# Diart 관련 import (try-except로 처리)
try:
    from diart import OnlineSpeakerDiarization
    from diart.sources import MicrophoneAudioSource, FileAudioSource
    from diart.blocks import SpeakerSegmentation
    import diart.operators as dops
    from diart.pipelines import OnlineSpeakerDiarizationPipeline
    DIART_AVAILABLE = True
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"Diart를 import할 수 없습니다: {e}")
    DIART_AVAILABLE = False

from src.config.settings import DIART_SETTINGS, DEVICE, ENV_SETTINGS

logger = logging.getLogger(__name__)

class DiartProcessor:
    """Diart 화자 분리 프로세서"""

    def __init__(self):
        if not DIART_AVAILABLE:
            raise ImportError("Diart가 설치되지 않았습니다. pip install diart로 설치하세요.")

        # Diart 설정
        self.duration = DIART_SETTINGS["duration"]
        self.step = DIART_SETTINGS["step"]
        self.latency = DIART_SETTINGS["latency"]
        self.device = DIART_SETTINGS["device"]
        self.max_speakers = DIART_SETTINGS["max_speakers"]

        # 임계값 설정
        self.tau_active = DIART_SETTINGS["tau_active"]
        self.rho_update = DIART_SETTINGS["rho_update"]
        self.delta_new = DIART_SETTINGS["delta_new"]
        self.gamma = DIART_SETTINGS["gamma"]
        self.beta = DIART_SETTINGS["beta"]

        # 파이프라인
        self.pipeline = None
        self.segmentation = None
        self.is_initialized = False

        # 화자 추적
        self.speaker_embeddings = {}
        self.speaker_count = 0
        self.active_speakers = set()

        # 통계
        self.total_segments_processed = 0
        self.total_processing_time = 0.0

        logger.info(f"DiartProcessor 초기화 (디바이스: {self.device})")

    def initialize(self) -> bool:
        """Diart 모델 초기화"""
        if self.is_initialized:
            return True

        try:
            logger.info("Diart 모델 로딩 중...")

            # Apple Silicon MPS 처리
            device = self.device
            if device == "mps" and torch.backends.mps.is_available():
                logger.info("Apple Silicon MPS 가속 사용")
            elif device == "mps" and not torch.backends.mps.is_available():
                device = "cpu"
                logger.warning("MPS를 사용할 수 없어 CPU 모드로 전환")

            # HuggingFace 토큰 설정
            use_auth_token = DIART_SETTINGS.get("use_auth_token")
            if use_auth_token:
                import os
                os.environ["HUGGINGFACE_HUB_TOKEN"] = use_auth_token

            # 온라인 화자 분리 파이프라인 생성
            self.pipeline = OnlineSpeakerDiarization(
                segmentation_duration=self.duration,
                step=self.step,
                latency=self.latency,
                tau_active=self.tau_active,
                rho_update=self.rho_update,
                delta_new=self.delta_new,
                gamma=self.gamma,
                beta=self.beta,
                max_speakers=self.max_speakers,
                device=torch.device(device) if device != "cpu" else None
            )

            self.is_initialized = True
            logger.info("✅ Diart 모델 로딩 완료")
            return True

        except Exception as e:
            logger.error(f"❌ Diart 모델 로딩 실패: {e}")
            return False

    def process_audio_chunk(self, audio_data: np.ndarray, sample_rate: int = 16000) -> List[Dict[str, any]]:
        """오디오 청크에서 화자 분리 수행"""
        if not self.is_initialized:
            if not self.initialize():
                return []

        start_time = time.time()

        try:
            # 오디오 데이터 전처리
            if len(audio_data.shape) > 1:
                audio_data = audio_data[:, 0]  # 스테레오면 모노로 변환

            # 임시 파일 생성
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                self._save_audio_as_wav(audio_data, temp_file.name, sample_rate)
                temp_path = temp_file.name

            # 파일 소스로 처리
            file_source = FileAudioSource(temp_path, sample_rate=sample_rate)

            # 화자 분리 수행
            segments = []
            for chunk in self.pipeline(file_source):
                for segment, track, label in chunk.itertracks(yield_label=True):
                    if segment.duration >= 0.5:  # 최소 0.5초 이상만 처리
                        # 화자 ID 정규화
                        speaker_id = self._normalize_speaker_id(label)

                        # 세그먼트 정보
                        segment_info = {
                            "start_time": segment.start,
                            "end_time": segment.end,
                            "duration": segment.duration,
                            "speaker_id": speaker_id,
                            "confidence": self._calculate_confidence(track),
                            "audio_data": self._extract_segment_audio(audio_data, segment, sample_rate)
                        }

                        segments.append(segment_info)
                        self._update_speaker_tracking(speaker_id)

            # 임시 파일 삭제
            Path(temp_path).unlink()

            processing_time = time.time() - start_time
            self.total_segments_processed += len(segments)
            self.total_processing_time += processing_time

            logger.debug(f"화자 분리 완료: {len(segments)}개 세그먼트 ({processing_time:.2f}s)")
            return segments

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"화자 분리 실패: {e} (처리시간: {processing_time:.2f}s)")
            return []

    def process_file(self, file_path: str) -> List[Dict[str, any]]:
        """오디오 파일 전체에서 화자 분리 수행"""
        if not self.is_initialized:
            if not self.initialize():
                return []

        try:
            logger.info(f"파일 화자 분리 시작: {file_path}")
            start_time = time.time()

            # 파일 소스 생성
            file_source = FileAudioSource(file_path, sample_rate=16000)

            # 전체 결과 수집
            all_segments = []
            chunk_count = 0

            for chunk in self.pipeline(file_source):
                chunk_count += 1
                logger.debug(f"청크 {chunk_count} 처리 중...")

                for segment, track, label in chunk.itertracks(yield_label=True):
                    if segment.duration >= 0.3:  # 최소 0.3초
                        speaker_id = self._normalize_speaker_id(label)

                        segment_info = {
                            "start_time": segment.start,
                            "end_time": segment.end,
                            "duration": segment.duration,
                            "speaker_id": speaker_id,
                            "confidence": self._calculate_confidence(track),
                            "chunk_id": chunk_count
                        }

                        all_segments.append(segment_info)
                        self._update_speaker_tracking(speaker_id)

            processing_time = time.time() - start_time

            # 세그먼트 정리 및 정렬
            all_segments.sort(key=lambda x: x["start_time"])

            logger.info(f"파일 화자 분리 완료: {len(all_segments)}개 세그먼트, "
                       f"{len(self.active_speakers)}명 화자 ({processing_time:.2f}s)")

            return all_segments

        except Exception as e:
            logger.error(f"파일 화자 분리 실패: {e}")
            return []

    def _normalize_speaker_id(self, label: any) -> str:
        """화자 ID 정규화"""
        if isinstance(label, str):
            if not label.startswith("speaker_"):
                return f"speaker_{label}"
            return label
        else:
            return f"speaker_{label}"

    def _calculate_confidence(self, track: any) -> float:
        """화자 분리 신뢰도 계산"""
        try:
            # track에서 신뢰도 정보 추출 (구체적인 구현은 Diart API에 따라 다를 수 있음)
            if hasattr(track, 'confidence'):
                return float(track.confidence)
            elif hasattr(track, 'score'):
                return float(track.score)
            else:
                return 0.8  # 기본값
        except Exception:
            return 0.8

    def _extract_segment_audio(self, full_audio: np.ndarray, segment, sample_rate: int) -> Optional[np.ndarray]:
        """세그먼트에서 해당하는 오디오 추출"""
        try:
            start_sample = int(segment.start * sample_rate)
            end_sample = int(segment.end * sample_rate)

            # 범위 확인
            if start_sample >= len(full_audio) or start_sample < 0:
                return None

            end_sample = min(end_sample, len(full_audio))

            return full_audio[start_sample:end_sample]

        except Exception as e:
            logger.error(f"세그먼트 오디오 추출 실패: {e}")
            return None

    def _update_speaker_tracking(self, speaker_id: str):
        """화자 추적 정보 업데이트"""
        if speaker_id not in self.active_speakers:
            self.active_speakers.add(speaker_id)
            self.speaker_count += 1
            logger.debug(f"새 화자 감지: {speaker_id}")

    def _save_audio_as_wav(self, audio_data: np.ndarray, filename: str, sample_rate: int):
        """오디오 데이터를 WAV 파일로 저장"""
        try:
            with wave.open(filename, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)

                # float32를 int16으로 변환
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())

        except Exception as e:
            logger.error(f"WAV 파일 저장 실패: {e}")
            raise

    def get_speaker_info(self) -> Dict[str, any]:
        """화자 정보 반환"""
        return {
            "total_speakers": len(self.active_speakers),
            "active_speakers": list(self.active_speakers),
            "speaker_count": self.speaker_count,
            "total_segments": self.total_segments_processed,
            "avg_processing_time": (
                self.total_processing_time / max(1, self.total_segments_processed)
            )
        }

    def reset_speakers(self):
        """화자 추적 정보 리셋"""
        self.active_speakers.clear()
        self.speaker_count = 0
        self.speaker_embeddings.clear()
        logger.info("화자 추적 정보 리셋")

    def get_model_info(self) -> Dict[str, any]:
        """모델 정보 반환"""
        return {
            "device": self.device,
            "duration": self.duration,
            "step": self.step,
            "latency": self.latency,
            "max_speakers": self.max_speakers,
            "is_initialized": self.is_initialized,
            "diart_available": DIART_AVAILABLE
        }

    def cleanup(self):
        """리소스 정리"""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None

        self.reset_speakers()
        self.is_initialized = False
        logger.info("DiartProcessor 정리 완료")

    def __del__(self):
        """소멸자"""
        self.cleanup()

# Diart가 사용 불가능한 경우를 위한 더미 클래스
class DummyDiartProcessor:
    """Diart 미설치 시 사용하는 더미 프로세서"""

    def __init__(self):
        logger.warning("Diart가 설치되지 않아 더미 프로세서를 사용합니다")
        self.is_initialized = False

    def initialize(self) -> bool:
        logger.warning("Diart가 설치되지 않았습니다")
        return False

    def process_audio_chunk(self, audio_data: np.ndarray, sample_rate: int = 16000) -> List[Dict[str, any]]:
        # 단일 화자로 가정하고 전체 오디오를 하나의 세그먼트로 반환
        return [{
            "start_time": 0.0,
            "end_time": len(audio_data) / sample_rate,
            "duration": len(audio_data) / sample_rate,
            "speaker_id": "speaker_0",
            "confidence": 1.0,
            "audio_data": audio_data
        }]

    def process_file(self, file_path: str) -> List[Dict[str, any]]:
        logger.warning("Diart 미설치로 화자 분리 불가")
        return []

    def get_speaker_info(self) -> Dict[str, any]:
        return {"total_speakers": 1, "active_speakers": ["speaker_0"]}

    def get_model_info(self) -> Dict[str, any]:
        return {"diart_available": False, "is_initialized": False}

    def cleanup(self):
        pass

# 전역 인스턴스 관리
_global_diart_processor: Optional[DiartProcessor] = None

def get_global_diart_processor():
    """전역 Diart 프로세서 인스턴스 반환"""
    global _global_diart_processor
    if _global_diart_processor is None:
        if DIART_AVAILABLE:
            _global_diart_processor = DiartProcessor()
        else:
            _global_diart_processor = DummyDiartProcessor()
    return _global_diart_processor

if __name__ == "__main__":
    # 테스트 코드
    if DIART_AVAILABLE:
        processor = DiartProcessor()

        try:
            if processor.initialize():
                print("✅ Diart 초기화 성공")
                print(f"모델 정보: {processor.get_model_info()}")

                # 더미 오디오로 테스트
                dummy_audio = np.random.random(32000) * 0.1  # 2초 더미 오디오
                result = processor.process_audio_chunk(dummy_audio)
                print(f"테스트 결과: {len(result)}개 세그먼트")

            else:
                print("❌ Diart 초기화 실패")

        except Exception as e:
            print(f"테스트 실패: {e}")
        finally:
            processor.cleanup()
    else:
        print("❌ Diart를 사용할 수 없습니다")