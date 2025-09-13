"""
Whisper 기반 음성 인식 처리 모듈
Apple Silicon MacBook Air M1 최적화
"""
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
import torch
from faster_whisper import WhisperModel
import tempfile
import wave
from pathlib import Path
import time

from src.config.settings import WHISPER_SETTINGS, DEVICE, ENV_SETTINGS

logger = logging.getLogger(__name__)

class WhisperProcessor:
    """Whisper 음성 인식 프로세서"""

    def __init__(self):
        self.model = None
        self.model_size = WHISPER_SETTINGS["model_size"]
        self.device = WHISPER_SETTINGS["device"]
        self.language = WHISPER_SETTINGS["language"]
        self.is_initialized = False

        # Whisper 설정
        self.beam_size = WHISPER_SETTINGS["beam_size"]
        self.best_of = WHISPER_SETTINGS["best_of"]
        self.temperature = WHISPER_SETTINGS["temperature"]
        self.vad_filter = WHISPER_SETTINGS["vad_filter"]
        self.vad_parameters = WHISPER_SETTINGS["vad_parameters"]

        # 통계
        self.total_transcriptions = 0
        self.total_processing_time = 0.0

        logger.info(f"WhisperProcessor 초기화 (모델: {self.model_size}, 디바이스: {self.device})")

    def initialize(self) -> bool:
        """Whisper 모델 초기화"""
        if self.is_initialized:
            return True

        try:
            logger.info(f"Whisper 모델 로딩 중: {self.model_size}")

            # Apple Silicon MPS 사용 시 특별 처리
            device = self.device
            if device == "mps":
                # faster-whisper는 MPS를 직접 지원하지 않으므로 CPU 사용
                device = "cpu"
                logger.info("MPS 환경에서 Whisper는 CPU 모드로 실행됩니다")

            # 모델 로드
            self.model = WhisperModel(
                self.model_size,
                device=device,
                compute_type=WHISPER_SETTINGS["compute_type"],
                download_root=ENV_SETTINGS["model_cache_dir"],
            )

            self.is_initialized = True
            logger.info("✅ Whisper 모델 로딩 완료")
            return True

        except Exception as e:
            logger.error(f"❌ Whisper 모델 로딩 실패: {e}")
            return False

    def transcribe_audio_chunk(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Dict[str, any]:
        """오디오 청크를 텍스트로 변환"""
        if not self.is_initialized:
            if not self.initialize():
                return {"text": "", "confidence": 0.0, "error": "모델 초기화 실패"}

        start_time = time.time()

        try:
            # 임시 파일로 저장
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                self._save_audio_as_wav(audio_data, temp_file.name, sample_rate)
                temp_path = temp_file.name

            # Whisper로 변환
            segments, info = self.model.transcribe(
                temp_path,
                language=self.language,
                beam_size=self.beam_size,
                best_of=self.best_of,
                temperature=self.temperature,
                condition_on_previous_text=WHISPER_SETTINGS["condition_on_previous_text"],
                initial_prompt=WHISPER_SETTINGS["initial_prompt"],
                vad_filter=self.vad_filter,
                vad_parameters=self.vad_parameters,
                word_timestamps=WHISPER_SETTINGS["word_timestamps"],
                hallucination_silence_threshold=WHISPER_SETTINGS["hallucination_silence_threshold"]
            )

            # 결과 처리
            transcription_text = ""
            word_timestamps = []
            avg_logprob = 0.0
            segment_count = 0

            for segment in segments:
                transcription_text += segment.text
                avg_logprob += segment.avg_logprob
                segment_count += 1

                # 단어별 타임스탬프
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        word_timestamps.append({
                            "word": word.word,
                            "start": word.start,
                            "end": word.end,
                            "probability": word.probability
                        })

            # 임시 파일 삭제
            Path(temp_path).unlink()

            # 신뢰도 계산 (logprob을 확률로 변환)
            confidence = 0.0
            if segment_count > 0:
                avg_logprob /= segment_count
                confidence = min(1.0, max(0.0, (avg_logprob + 5) / 5))  # -5~0을 0~1로 변환

            processing_time = time.time() - start_time

            # 통계 업데이트
            self.total_transcriptions += 1
            self.total_processing_time += processing_time

            result = {
                "text": transcription_text.strip(),
                "confidence": confidence,
                "language": info.language,
                "language_probability": info.language_probability,
                "processing_time": processing_time,
                "word_timestamps": word_timestamps,
                "segment_count": segment_count
            }

            if transcription_text.strip():
                logger.debug(f"변환 결과: '{transcription_text.strip()[:50]}...' (신뢰도: {confidence:.2f})")

            return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"음성 인식 실패: {e} (처리시간: {processing_time:.2f}s)")
            return {
                "text": "",
                "confidence": 0.0,
                "error": str(e),
                "processing_time": processing_time
            }

    def transcribe_file(self, file_path: str) -> Dict[str, any]:
        """오디오 파일 전체를 텍스트로 변환"""
        if not self.is_initialized:
            if not self.initialize():
                return {"text": "", "confidence": 0.0, "error": "모델 초기화 실패"}

        start_time = time.time()

        try:
            logger.info(f"파일 변환 시작: {file_path}")

            # Whisper로 변환
            segments, info = self.model.transcribe(
                file_path,
                language=self.language,
                beam_size=self.beam_size,
                best_of=self.best_of,
                temperature=self.temperature,
                condition_on_previous_text=WHISPER_SETTINGS["condition_on_previous_text"],
                initial_prompt=WHISPER_SETTINGS["initial_prompt"],
                vad_filter=self.vad_filter,
                vad_parameters=self.vad_parameters,
                word_timestamps=WHISPER_SETTINGS["word_timestamps"]
            )

            # 결과 수집
            full_transcription = ""
            segment_details = []
            total_logprob = 0.0
            segment_count = 0

            for segment in segments:
                full_transcription += segment.text + " "
                total_logprob += segment.avg_logprob
                segment_count += 1

                segment_info = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "confidence": min(1.0, max(0.0, (segment.avg_logprob + 5) / 5))
                }

                # 단어별 정보
                if hasattr(segment, 'words') and segment.words:
                    segment_info["words"] = [
                        {
                            "word": word.word,
                            "start": word.start,
                            "end": word.end,
                            "probability": word.probability
                        }
                        for word in segment.words
                    ]

                segment_details.append(segment_info)

            # 전체 신뢰도 계산
            avg_confidence = 0.0
            if segment_count > 0:
                avg_logprob = total_logprob / segment_count
                avg_confidence = min(1.0, max(0.0, (avg_logprob + 5) / 5))

            processing_time = time.time() - start_time

            result = {
                "text": full_transcription.strip(),
                "confidence": avg_confidence,
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments": segment_details,
                "segment_count": segment_count,
                "processing_time": processing_time
            }

            logger.info(f"파일 변환 완료: {len(full_transcription)}글자, {processing_time:.2f}초")
            return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"파일 변환 실패: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "error": str(e),
                "processing_time": processing_time
            }

    def _save_audio_as_wav(self, audio_data: np.ndarray, filename: str, sample_rate: int):
        """오디오 데이터를 WAV 파일로 저장"""
        try:
            with wave.open(filename, 'wb') as wav_file:
                wav_file.setnchannels(1)  # 모노
                wav_file.setsampwidth(2)  # 16비트
                wav_file.setframerate(sample_rate)

                # float32를 int16으로 변환
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())

        except Exception as e:
            logger.error(f"WAV 파일 저장 실패: {e}")
            raise

    def get_model_info(self) -> Dict[str, any]:
        """모델 정보 반환"""
        return {
            "model_size": self.model_size,
            "device": self.device,
            "language": self.language,
            "is_initialized": self.is_initialized,
            "total_transcriptions": self.total_transcriptions,
            "avg_processing_time": (
                self.total_processing_time / self.total_transcriptions
                if self.total_transcriptions > 0 else 0.0
            )
        }

    def cleanup(self):
        """리소스 정리"""
        if self.model is not None:
            del self.model
            self.model = None
        self.is_initialized = False
        logger.info("WhisperProcessor 정리 완료")

    def __del__(self):
        """소멸자"""
        self.cleanup()

# 전역 인스턴스 관리
_global_whisper_processor: Optional[WhisperProcessor] = None

def get_global_whisper_processor() -> WhisperProcessor:
    """전역 Whisper 프로세서 인스턴스 반환"""
    global _global_whisper_processor
    if _global_whisper_processor is None:
        _global_whisper_processor = WhisperProcessor()
    return _global_whisper_processor

if __name__ == "__main__":
    # 테스트 코드
    processor = WhisperProcessor()

    try:
        # 초기화 테스트
        if processor.initialize():
            print("✅ Whisper 초기화 성공")
            print(f"모델 정보: {processor.get_model_info()}")

            # 더미 오디오로 테스트
            dummy_audio = np.random.random(16000) * 0.1  # 1초 더미 오디오
            result = processor.transcribe_audio_chunk(dummy_audio)
            print(f"테스트 결과: {result}")

        else:
            print("❌ Whisper 초기화 실패")

    except Exception as e:
        print(f"테스트 실패: {e}")
    finally:
        processor.cleanup()