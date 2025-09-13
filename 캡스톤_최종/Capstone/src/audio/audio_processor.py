"""
오디오 전처리 모듈
"""
import numpy as np
from typing import Optional, Tuple, List
import librosa
from scipy import signal

from ..config.settings import AUDIO_SETTINGS

class AudioProcessor:
    """오디오 전처리 클래스"""
    
    def __init__(
        self,
        sample_rate: int = AUDIO_SETTINGS["sample_rate"],
        chunk_duration: float = AUDIO_SETTINGS["chunk_duration"],
    ):
        """
        오디오 전처리기 초기화
        
        Args:
            sample_rate: 샘플링 레이트 (Hz)
            chunk_duration: 청크 길이 (초)
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        오디오 정규화
        
        Args:
            audio: 입력 오디오 데이터
            
        Returns:
            정규화된 오디오 데이터
        """
        if len(audio) == 0:
            return audio
        
        # float32로 변환
        audio = audio.astype(np.float32)
        
        # DC 오프셋 제거
        audio = audio - np.mean(audio)
        
        # 피크 정규화
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        
        return audio
    
    def apply_preemphasis(self, audio: np.ndarray, preemph: float = 0.97) -> np.ndarray:
        """
        프리엠파시스 필터 적용
        
        Args:
            audio: 입력 오디오 데이터
            preemph: 프리엠파시스 계수
            
        Returns:
            필터링된 오디오 데이터
        """
        return signal.lfilter([1, -preemph], [1], audio)
    
    def apply_noise_reduction(self, audio: np.ndarray, noise_threshold: float = 0.01) -> np.ndarray:
        """
        간단한 노이즈 감소
        
        Args:
            audio: 입력 오디오 데이터
            noise_threshold: 노이즈 임계값
            
        Returns:
            노이즈가 감소된 오디오 데이터
        """
        # 무음 구간 감지
        is_silence = np.abs(audio) < noise_threshold
        
        # 무음 구간을 0으로 설정
        audio_denoised = audio.copy()
        audio_denoised[is_silence] = 0
        
        return audio_denoised
    
    def detect_speech_segments(
        self,
        audio: np.ndarray,
        min_silence_duration: float = 0.3,
        min_speech_duration: float = 0.5,
        threshold: float = 0.01
    ) -> List[Tuple[int, int]]:
        """
        음성 구간 감지
        
        Args:
            audio: 입력 오디오 데이터
            min_silence_duration: 최소 무음 구간 길이 (초)
            min_speech_duration: 최소 음성 구간 길이 (초)
            threshold: 음성 감지 임계값
            
        Returns:
            음성 구간 리스트 [(시작 샘플, 종료 샘플), ...]
        """
        # 에너지 계산
        energy = librosa.feature.rms(y=audio)[0]
        
        # 음성/무음 구간 마스크
        is_speech = energy > threshold
        
        # 최소 무음/음성 구간 길이 (샘플)
        min_silence_samples = int(min_silence_duration * self.sample_rate)
        min_speech_samples = int(min_speech_duration * self.sample_rate)
        
        # 구간 감지
        segments = []
        start_idx = None
        
        for i in range(len(is_speech)):
            if is_speech[i] and start_idx is None:
                # 음성 구간 시작
                start_idx = i
            elif not is_speech[i] and start_idx is not None:
                # 음성 구간 종료
                duration = i - start_idx
                if duration >= min_speech_samples:
                    segments.append((start_idx, i))
                start_idx = None
        
        # 마지막 구간 처리
        if start_idx is not None:
            duration = len(is_speech) - start_idx
            if duration >= min_speech_samples:
                segments.append((start_idx, len(is_speech)))
        
        return segments
    
    def process_chunk(
        self,
        audio: np.ndarray,
        apply_noise_reduction: bool = True,
        apply_preemphasis: bool = True
    ) -> Optional[np.ndarray]:
        """
        오디오 청크 전처리
        
        Args:
            audio: 입력 오디오 데이터
            apply_noise_reduction: 노이즈 감소 적용 여부
            apply_preemphasis: 프리엠파시스 필터 적용 여부
            
        Returns:
            전처리된 오디오 데이터 (무음이면 None)
        """
        if len(audio) == 0:
            return None
        
        # 정규화
        audio = self.normalize_audio(audio)
        
        # 무음 체크
        if np.max(np.abs(audio)) < 0.01:
            return None
        
        # 노이즈 감소
        if apply_noise_reduction:
            audio = self.apply_noise_reduction(audio)
        
        # 프리엠파시스 필터
        if apply_preemphasis:
            audio = self.apply_preemphasis(audio)
        
        return audio
    
    def split_into_chunks(
        self,
        audio: np.ndarray,
        overlap: float = 0.3
    ) -> List[np.ndarray]:
        """
        오디오를 청크로 분할
        
        Args:
            audio: 입력 오디오 데이터
            overlap: 청크 간 오버랩 비율 (0.0 ~ 1.0)
            
        Returns:
            청크 리스트
        """
        if len(audio) < self.chunk_samples:
            return [audio]
        
        chunks = []
        step = int(self.chunk_samples * (1 - overlap))
        
        for i in range(0, len(audio) - self.chunk_samples + 1, step):
            chunk = audio[i:i + self.chunk_samples]
            chunks.append(chunk)
        
        return chunks 