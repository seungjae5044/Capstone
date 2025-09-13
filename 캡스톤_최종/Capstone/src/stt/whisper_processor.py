"""
Whisper 기반 STT 처리 모듈
"""
import os
import sys
import time
from contextlib import contextmanager
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
from faster_whisper import WhisperModel
from rich.console import Console

from ..config.settings import WHISPER_SETTINGS

@contextmanager
def suppress_stdout():
    """Whisper 로그를 억제하는 컨텍스트 매니저"""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

class WhisperProcessor:
    """Whisper 기반 STT 처리 클래스"""
    
    def __init__(
        self,
        model_size: str = WHISPER_SETTINGS["model_size"],
        device: str = WHISPER_SETTINGS["device"],
        compute_type: str = WHISPER_SETTINGS["compute_type"],
        language: str = WHISPER_SETTINGS["language"],
    ):
        """
        Whisper 프로세서 초기화
        
        Args:
            model_size: 모델 크기 ("tiny", "base", "small", "medium", "large-v3")
            device: 실행 디바이스 ("cpu", "cuda", "mps")
            compute_type: 계산 타입 ("int8", "int8_float16", "float16", "float32")
            language: 인식할 언어 코드
        """
        self.console = Console()
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        
        # 성능 측정용
        self.processing_times: List[float] = []
        self.total_audio_processed: float = 0.0
        
        # 컨텍스트 버퍼
        self.context_buffer: str = ""
        self.max_context_length: int = 200
        
        # 모델 로드
        self._load_model()
    
    def _load_model(self) -> None:
        """Whisper 모델 로드"""
        self.console.print(f"[yellow]🤖 Whisper {self.model_size} 모델 로딩 중...[/yellow]")
        
        try:
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=0,  # 자동으로 최적 스레드 수 설정
                num_workers=1   # 실시간 처리용
            )
            self.console.print("[green]✅ Whisper 모델 로딩 완료![/green]")
            
        except Exception as e:
            self.console.print(f"[red]❌ 모델 로딩 실패: {e}[/red]")
            raise
    
    def transcribe(
        self,
        audio: np.ndarray,
        condition_on_previous_text: bool = WHISPER_SETTINGS["condition_on_previous_text"],
        beam_size: int = WHISPER_SETTINGS["beam_size"],
        best_of: int = WHISPER_SETTINGS["best_of"],
        temperature: float = WHISPER_SETTINGS["temperature"],
        vad_filter: bool = WHISPER_SETTINGS["vad_filter"],
        vad_parameters: Dict[str, Any] = WHISPER_SETTINGS["vad_parameters"],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        오디오를 텍스트로 변환
        
        Args:
            audio: 입력 오디오 데이터
            condition_on_previous_text: 이전 텍스트를 조건으로 사용
            beam_size: 빔 서치 크기
            best_of: 최적 결과 수
            temperature: 샘플링 온도
            vad_filter: 음성 활동 감지 필터 사용
            vad_parameters: VAD 파라미터
            
        Returns:
            (변환된 텍스트, 메타데이터) 튜플
        """
        start_time = time.time()
        
        try:
            # float32로 변환
            audio = audio.astype(np.float32)
            
            # 음성이 있는지 간단한 체크
            if np.max(np.abs(audio)) < 0.01:
                return "", {"error": "무음"}
            
            # Whisper로 변환
            with suppress_stdout():
                segments, info = self.model.transcribe(
                    audio,
                    language=self.language,
                    task="transcribe",
                    vad_filter=vad_filter,
                    vad_parameters=vad_parameters,
                    temperature=temperature,
                    beam_size=beam_size,
                    best_of=best_of,
                    condition_on_previous_text=condition_on_previous_text,
                    initial_prompt=self.context_buffer if condition_on_previous_text else None,
                )
            
            # 세그먼트에서 텍스트 추출
            text_parts = []
            metadata = {
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments": [],
            }
            
            for segment in segments:
                text_parts.append(segment.text.strip())
                metadata["segments"].append({
                    "text": segment.text,
                    "start": segment.start,
                    "end": segment.end,
                    "confidence": segment.confidence,
                })
            
            text = " ".join(text_parts)
            
            # 컨텍스트 버퍼 업데이트
            if text:
                self.context_buffer = (self.context_buffer + " " + text)[-self.max_context_length:]
            
            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_audio_processed += len(audio) / 16000  # 샘플 수를 초 단위로 변환
            
            return text, metadata
            
        except Exception as e:
            self.console.print(f"[red]❌ 변환 오류: {e}[/red]")
            return "", {"error": str(e)}
    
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
        
        avg_time = np.mean(self.processing_times[-10:])  # 최근 10개 평균
        min_time = np.min(self.processing_times)
        max_time = np.max(self.processing_times)
        rtf = avg_time / (len(self.processing_times[-1]) / 16000)  # Real-time factor
        
        return {
            "avg_processing_time": avg_time,
            "min_processing_time": min_time,
            "max_processing_time": max_time,
            "real_time_factor": rtf,
            "total_audio_processed": self.total_audio_processed,
        }
    
    def reset(self) -> None:
        """상태 초기화"""
        self.context_buffer = ""
        self.processing_times.clear()
        self.total_audio_processed = 0.0 