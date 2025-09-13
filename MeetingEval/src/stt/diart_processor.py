"""
Diart 기반 화자 분리 모듈
"""
import time
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from pyannote.core import Annotation, Segment, SlidingWindowFeature, SlidingWindow
from rich.console import Console

from ..config.settings import DIART_SETTINGS

class DiartProcessor:
    """Diart 기반 화자 분리 클래스"""
    
    def __init__(
        self,
        duration: float = DIART_SETTINGS["duration"],
        step: float = DIART_SETTINGS["step"],
        latency: str = DIART_SETTINGS["latency"],
        tau_active: float = DIART_SETTINGS["tau_active"],
        rho_update: float = DIART_SETTINGS["rho_update"],
        delta_new: float = DIART_SETTINGS["delta_new"],
        device: str = DIART_SETTINGS["device"],
    ):
        """
        Diart 프로세서 초기화
        
        Args:
            duration: 분석 윈도우 길이 (초)
            step: 분석 스텝 크기 (초)
            latency: 지연 시간 최적화 모드
            tau_active: 활성 임계값
            rho_update: 업데이트 임계값
            delta_new: 새로운 화자 임계값
            device: 실행 디바이스
        """
        self.console = Console()
        self.config = SpeakerDiarizationConfig(
            duration=duration,
            step=step,
            latency=latency,
            tau_active=tau_active,
            rho_update=rho_update,
            delta_new=delta_new,
            device=device,
        )
        
        # 성능 측정용
        self.processing_times: List[float] = []
        self.total_audio_processed: float = 0.0
        
        # 모델 로드
        self._load_model()
    
    def _load_model(self) -> None:
        """Diart 모델 로드"""
        self.console.print("[yellow]🤖 Diart 모델 로딩 중...[/yellow]")
        
        try:
            self.model = SpeakerDiarization(self.config)
            self.console.print("[green]✅ Diart 모델 로딩 완료![/green]")
            
        except Exception as e:
            self.console.print(f"[red]❌ 모델 로딩 실패: {e}[/red]")
            raise
    
    def process_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> Tuple[Annotation, Dict[str, Any]]:
        """
        오디오에서 화자 분리 수행
        
        Args:
            audio: 입력 오디오 데이터
            sample_rate: 샘플링 레이트
            
        Returns:
            (화자 분리 결과, 메타데이터) 튜플
        """
        start_time = time.time()
        
        try:
            # float32로 변환
            audio = audio.astype(np.float32)
            
            # 음성이 있는지 간단한 체크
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
                    "confidence": track.confidence if hasattr(track, "confidence") else None,
                })
            
            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_audio_processed += len(audio) / sample_rate
            
            return diarization, metadata
            
        except Exception as e:
            self.console.print(f"[red]❌ 화자 분리 오류: {e}[/red]")
            return Annotation(), {"error": str(e)}
    
    def merge_segments(
        self,
        diarization: Annotation,
        collar: float = 0.05
    ) -> Annotation:
        """
        인접한 동일 화자 세그먼트 병합
        
        Args:
            diarization: 화자 분리 결과
            collar: 병합할 최대 간격 (초)
            
        Returns:
            병합된 화자 분리 결과
        """
        return diarization.support(collar)
    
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
        
        for segment, track, speaker in diarization.itertracks(yield_label=True):
            if segment.duration >= min_duration:
                speaker_id = int(speaker.split("speaker")[1])
                segments.append((speaker_id, segment))
        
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
        
        for speaker in diarization.labels():
            speaker_id = int(speaker.split("speaker")[1])
            duration = diarization.label_duration(speaker)
            num_segments = len(list(diarization.label_timeline(speaker)))
            
            stats[speaker_id] = {
                "total_duration": duration,
                "num_segments": num_segments,
                "avg_segment_duration": duration / num_segments if num_segments > 0 else 0.0,
            }
        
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
        
        avg_time = np.mean(self.processing_times[-10:])  # 최근 10개 평균
        min_time = np.min(self.processing_times)
        max_time = np.max(self.processing_times)
        
        # Real-time factor 계산 수정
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
    
    def reset(self) -> None:
        """상태 초기화"""
        self.processing_times.clear()
        self.total_audio_processed = 0.0 