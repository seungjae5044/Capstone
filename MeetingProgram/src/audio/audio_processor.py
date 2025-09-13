"""
실시간 오디오 처리 모듈
Apple Silicon MacBook Air M1 최적화
"""
import numpy as np
import sounddevice as sd
import librosa
import logging
from typing import Optional, Callable, List, Tuple
import threading
import queue
import time
from pathlib import Path
import wave
from pydub import AudioSegment
import tempfile
import asyncio

from src.config.settings import AUDIO_SETTINGS

logger = logging.getLogger(__name__)

class AudioProcessor:
    """실시간 오디오 처리 클래스"""

    def __init__(self):
        self.sample_rate = AUDIO_SETTINGS["sample_rate"]
        self.chunk_duration = AUDIO_SETTINGS["chunk_duration"]
        self.channels = AUDIO_SETTINGS["channels"]
        self.buffer_size = AUDIO_SETTINGS["buffer_size"]
        self.format = AUDIO_SETTINGS["format"]

        # 오디오 품질 설정
        self.silence_threshold = AUDIO_SETTINGS["silence_threshold"]
        self.min_speech_duration = AUDIO_SETTINGS["min_speech_duration"]
        self.min_silence_duration = AUDIO_SETTINGS["min_silence_duration"]
        self.noise_gate = AUDIO_SETTINGS["noise_gate"]
        self.auto_gain_control = AUDIO_SETTINGS["auto_gain_control"]

        # 실시간 처리 상태
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.processed_queue = queue.Queue()
        self.recording_thread = None
        self.processing_thread = None

        # 오디오 버퍼
        self.audio_buffer = []
        self.chunk_size = int(self.sample_rate * self.chunk_duration)

        # 콜백 함수들
        self.on_chunk_ready: Optional[Callable] = None
        self.on_voice_activity: Optional[Callable] = None

        # 통계
        self.total_processed_chunks = 0
        self.total_silence_chunks = 0

        logger.info("AudioProcessor 초기화 완료")

    def set_chunk_callback(self, callback: Callable[[np.ndarray, float], None]):
        """오디오 청크 콜백 설정"""
        self.on_chunk_ready = callback

    def set_voice_activity_callback(self, callback: Callable[[bool], None]):
        """음성 활동 감지 콜백 설정"""
        self.on_voice_activity = callback

    def start_recording(self, device: Optional[int] = None) -> bool:
        """실시간 녹음 시작"""
        if self.is_recording:
            logger.warning("이미 녹음 중입니다")
            return False

        try:
            # 오디오 장치 확인
            self._check_audio_device(device)

            # 상태 초기화
            self.is_recording = True
            self.audio_buffer.clear()
            self.total_processed_chunks = 0
            self.total_silence_chunks = 0

            # 녹음 스레드 시작
            self.recording_thread = threading.Thread(
                target=self._recording_loop,
                args=(device,),
                daemon=True
            )
            self.recording_thread.start()

            # 처리 스레드 시작
            self.processing_thread = threading.Thread(
                target=self._processing_loop,
                daemon=True
            )
            self.processing_thread.start()

            logger.info("🎤 실시간 녹음 시작")
            return True

        except Exception as e:
            logger.error(f"녹음 시작 실패: {e}")
            self.stop_recording()
            return False

    def stop_recording(self):
        """실시간 녹음 중지"""
        if not self.is_recording:
            return

        logger.info("🛑 녹음 중지 중...")
        self.is_recording = False

        # 스레드 종료 대기
        if self.recording_thread:
            self.recording_thread.join(timeout=2.0)
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)

        # 큐 비우기
        self._clear_queue(self.audio_queue)
        self._clear_queue(self.processed_queue)

        logger.info("✅ 녹음 중지 완료")

    def _recording_loop(self, device: Optional[int]):
        """녹음 루프 (별도 스레드)"""
        try:
            # sounddevice 스트림 설정
            with sd.InputStream(
                device=device,
                channels=self.channels,
                samplerate=self.sample_rate,
                blocksize=self.buffer_size,
                dtype=self.format,
                callback=self._audio_callback
            ) as stream:
                logger.info(f"오디오 스트림 시작 (장치: {stream.device})")

                while self.is_recording:
                    time.sleep(0.1)

        except Exception as e:
            logger.error(f"녹음 루프 오류: {e}")
            self.is_recording = False

    def _audio_callback(self, indata: np.ndarray, frames: int, time, status):
        """sounddevice 콜백 함수"""
        if status:
            logger.warning(f"오디오 스트림 상태: {status}")

        if self.is_recording:
            # 오디오 데이터를 큐에 추가
            audio_data = indata[:, 0] if indata.ndim > 1 else indata
            self.audio_queue.put(audio_data.copy())

    def _processing_loop(self):
        """오디오 처리 루프 (별도 스레드)"""
        while self.is_recording:
            try:
                # 큐에서 오디오 데이터 가져오기
                audio_chunk = self.audio_queue.get(timeout=0.5)
                self.audio_buffer.extend(audio_chunk)

                # 충분한 데이터가 모이면 처리
                if len(self.audio_buffer) >= self.chunk_size:
                    chunk_data = np.array(self.audio_buffer[:self.chunk_size])
                    self.audio_buffer = self.audio_buffer[self.chunk_size:]

                    # 오디오 전처리
                    processed_chunk = self._preprocess_audio(chunk_data)

                    # 음성 활동 감지
                    has_voice = self._detect_voice_activity(processed_chunk)

                    # 콜백 호출
                    if self.on_chunk_ready:
                        self.on_chunk_ready(processed_chunk, time.time())

                    if self.on_voice_activity:
                        self.on_voice_activity(has_voice)

                    # 통계 업데이트
                    self.total_processed_chunks += 1
                    if not has_voice:
                        self.total_silence_chunks += 1

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"오디오 처리 오류: {e}")

    def _preprocess_audio(self, audio_chunk: np.ndarray) -> np.ndarray:
        """오디오 전처리"""
        try:
            # 노이즈 게이트 적용
            audio_chunk = self._apply_noise_gate(audio_chunk)

            # 자동 볼륨 조절
            if self.auto_gain_control:
                audio_chunk = self._apply_agc(audio_chunk)

            # 정규화
            if np.max(np.abs(audio_chunk)) > 0:
                audio_chunk = audio_chunk / np.max(np.abs(audio_chunk))

            return audio_chunk

        except Exception as e:
            logger.error(f"오디오 전처리 오류: {e}")
            return audio_chunk

    def _apply_noise_gate(self, audio: np.ndarray) -> np.ndarray:
        """노이즈 게이트 적용"""
        # RMS 계산
        rms = np.sqrt(np.mean(audio**2))
        rms_db = 20 * np.log10(rms + 1e-8)

        # 노이즈 게이트보다 낮으면 음소거
        if rms_db < self.noise_gate:
            return np.zeros_like(audio)
        return audio

    def _apply_agc(self, audio: np.ndarray) -> np.ndarray:
        """자동 볼륨 조절"""
        rms = np.sqrt(np.mean(audio**2))
        target_rms = 0.1  # 목표 RMS

        if rms > 1e-8:
            gain = target_rms / rms
            gain = np.clip(gain, 0.1, 10.0)  # 게인 제한
            return audio * gain
        return audio

    def _detect_voice_activity(self, audio: np.ndarray) -> bool:
        """음성 활동 감지 (VAD)"""
        # RMS 기반 간단한 VAD
        rms = np.sqrt(np.mean(audio**2))
        return rms > self.silence_threshold

    def _check_audio_device(self, device: Optional[int]):
        """오디오 장치 확인"""
        devices = sd.query_devices()
        if device is not None:
            if device >= len(devices):
                raise ValueError(f"잘못된 오디오 장치 ID: {device}")

        logger.info("사용 가능한 오디오 장치:")
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                logger.info(f"  {i}: {dev['name']} ({dev['hostapi']})")

    def load_audio_file(self, file_path: str) -> Tuple[np.ndarray, int]:
        """오디오 파일 로드"""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"오디오 파일을 찾을 수 없습니다: {file_path}")

            # librosa로 로드
            audio_data, sr = librosa.load(
                str(file_path),
                sr=self.sample_rate,
                mono=True
            )

            logger.info(f"오디오 파일 로드: {file_path.name} ({len(audio_data)/sr:.2f}초)")
            return audio_data, sr

        except Exception as e:
            logger.error(f"오디오 파일 로드 실패: {e}")
            raise

    def save_audio_chunk(self, audio_data: np.ndarray, file_path: str):
        """오디오 청크를 파일로 저장"""
        try:
            # WAV 파일로 저장
            with wave.open(file_path, 'wb') as wav_file:
                wav_file.setnchannels(self.channels)
                wav_file.setsampwidth(2)  # 16비트
                wav_file.setframerate(self.sample_rate)

                # float32 -> int16 변환
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())

            logger.debug(f"오디오 청크 저장: {file_path}")

        except Exception as e:
            logger.error(f"오디오 저장 실패: {e}")

    def get_audio_stats(self) -> dict:
        """오디오 처리 통계 반환"""
        silence_ratio = 0
        if self.total_processed_chunks > 0:
            silence_ratio = self.total_silence_chunks / self.total_processed_chunks

        return {
            "total_chunks": self.total_processed_chunks,
            "silence_chunks": self.total_silence_chunks,
            "silence_ratio": silence_ratio,
            "sample_rate": self.sample_rate,
            "chunk_duration": self.chunk_duration,
            "is_recording": self.is_recording,
        }

    def _clear_queue(self, q: queue.Queue):
        """큐 비우기"""
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    def __del__(self):
        """소멸자"""
        if self.is_recording:
            self.stop_recording()

# 파일 기반 오디오 처리를 위한 유틸리티 클래스
class FileAudioProcessor:
    """파일 기반 오디오 처리"""

    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 2.0):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)

    def process_file(self, file_path: str, callback: Callable[[np.ndarray, float], None]):
        """오디오 파일을 청크 단위로 처리"""
        try:
            audio_data, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)

            total_chunks = len(audio_data) // self.chunk_size
            logger.info(f"파일 처리 시작: {total_chunks}개 청크")

            for i in range(0, len(audio_data), self.chunk_size):
                chunk = audio_data[i:i + self.chunk_size]

                # 청크가 짧으면 패딩
                if len(chunk) < self.chunk_size:
                    chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)))

                # 타임스탬프 계산
                timestamp = i / self.sample_rate

                # 콜백 호출
                callback(chunk, timestamp)

            logger.info("파일 처리 완료")

        except Exception as e:
            logger.error(f"파일 처리 실패: {e}")
            raise

if __name__ == "__main__":
    # 테스트 코드
    def test_callback(chunk, timestamp):
        rms = np.sqrt(np.mean(chunk**2))
        print(f"청크 [{timestamp:.1f}s]: RMS={rms:.4f}")

    processor = AudioProcessor()
    processor.set_chunk_callback(test_callback)

    try:
        print("5초간 녹음 테스트...")
        processor.start_recording()
        time.sleep(5)
        processor.stop_recording()

        stats = processor.get_audio_stats()
        print(f"통계: {stats}")

    except Exception as e:
        print(f"테스트 실패: {e}")