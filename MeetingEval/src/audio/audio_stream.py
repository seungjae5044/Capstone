"""
실시간 오디오 스트림 처리 모듈
"""
import queue
import threading
import time
import logging
from typing import Optional, Callable, Any
import numpy as np
import sounddevice as sd
from rx.subject import Subject
from rx import Observable, operators as ops

from ..config.settings import AUDIO_SETTINGS

class AudioStream:
    """실시간 오디오 스트림 처리 클래스"""

    def __init__(
        self,
        sample_rate: int = AUDIO_SETTINGS["sample_rate"],
        chunk_duration: float = AUDIO_SETTINGS["chunk_duration"],
        channels: int = AUDIO_SETTINGS["channels"],
        device: Optional[int] = AUDIO_SETTINGS["device"],
        callback: Optional[Callable[[np.ndarray], Any]] = None,
    ):
        """
        오디오 스트림 초기화

        Args:
            sample_rate: 샘플링 레이트 (Hz)
            chunk_duration: 청크 길이 (초)
            channels: 오디오 채널 수
            device: 오디오 장치 ID (None: 기본 장치)
            callback: 오디오 데이터 콜백 함수
        """
        self.logger = logging.getLogger(__name__)
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.channels = channels
        self.device = device
        self.callback = callback
        
        # 오디오 처리 설정
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.block_size = int(sample_rate * 0.1)  # 100ms 블록
        
        # 스트림 상태
        self.is_recording = False
        self.stream: Optional[sd.InputStream] = None
        self.audio_queue: queue.Queue = queue.Queue()
        
        # Rx 스트림
        self.stream_subject = Subject()
        
        # 오디오 버퍼
        self.audio_buffer = np.array([], dtype=np.float32)
        
        # 처리 스레드
        self.processing_thread: Optional[threading.Thread] = None
    
    def audio_callback(self, indata: np.ndarray, frames: int, time_info: dict, status: sd.CallbackFlags) -> None:
        """
        오디오 입력 콜백

        Args:
            indata: 입력 오디오 데이터
            frames: 프레임 수
            time_info: 시간 정보
            status: 상태 플래그
        """
        if status:
            self.logger.warning(f"오디오 상태: {status}")

        if self.is_recording:
            try:
                # 모노 채널로 변환
                audio_data = indata[:, 0] if indata.ndim > 1 else indata
                self.audio_queue.put(audio_data.copy())
            except Exception as e:
                self.logger.error(f"오디오 콜백 처리 중 오류: {e}")
    
    def process_audio_chunk(self) -> None:
        """오디오 청크 처리 스레드"""
        while self.is_recording:
            try:
                # 큐에서 오디오 데이터 가져오기
                if not self.audio_queue.empty():
                    chunk = self.audio_queue.get_nowait()
                    self.audio_buffer = np.concatenate([self.audio_buffer, chunk])
                    
                    # 충분한 길이가 모이면 처리
                    if len(self.audio_buffer) >= self.chunk_samples:
                        # 처리할 청크 추출
                        process_chunk = self.audio_buffer[:self.chunk_samples]
                        # 오버랩 비율 조정 (30%)
                        overlap_samples = int(self.chunk_samples * 0.3)
                        self.audio_buffer = self.audio_buffer[self.chunk_samples - overlap_samples:]
                        
                        # Rx 스트림으로 전송
                        self.stream_subject.on_next(process_chunk)
                        
                        # 콜백이 있으면 호출
                        if self.callback:
                            self.callback(process_chunk)
                
                time.sleep(0.01)  # CPU 사용량 감소

            except queue.Empty:
                time.sleep(0.01)
            except Exception as e:
                self.logger.error(f"오디오 처리 오류: {e}")
    
    def start(self) -> None:
        """오디오 스트림 시작"""
        if self.is_recording:
            self.logger.warning("이미 녹음 중입니다.")
            return

        self.logger.info("오디오 스트림 시작...")
        self.is_recording = True

        # 오디오 스트림 시작
        try:
            self.stream = sd.InputStream(
                callback=self.audio_callback,
                channels=self.channels,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                dtype=np.float32,
                device=self.device
            )
            self.stream.start()

            # 처리 스레드 시작
            self.processing_thread = threading.Thread(target=self.process_audio_chunk)
            self.processing_thread.daemon = True
            self.processing_thread.start()

            self.logger.info("오디오 스트림 시작됨")

        except Exception as e:
            self.logger.error(f"오디오 스트림 시작 실패: {e}")
            self.stop()
    
    def stop(self) -> None:
        """오디오 스트림 중지"""
        if not self.is_recording:
            return

        self.logger.info("오디오 스트림 중지 중...")
        self.is_recording = False

        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
        except Exception as e:
            self.logger.error(f"스트림 중지 중 오류: {e}")

        if self.processing_thread:
            self.processing_thread.join(timeout=1.0)
            if self.processing_thread.is_alive():
                self.logger.warning("처리 스레드가 정상적으로 종료되지 않음")

        # 버퍼 초기화
        self.audio_buffer = np.array([], dtype=np.float32)
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        self.logger.info("오디오 스트림 중지됨")
    
    def get_stream(self) -> Observable:
        """
        Rx 스트림 반환
        
        Returns:
            Observable: 오디오 데이터 스트림
        """
        return self.stream_subject.pipe(
            ops.map(lambda x: x.astype(np.float32)),  # float32로 변환
            ops.filter(lambda x: np.max(np.abs(x)) > 0.01),  # 무음 필터링
        )
    
    def __enter__(self):
        """컨텍스트 매니저 진입"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """컨텍스트 매니저 종료"""
        self.stop() 