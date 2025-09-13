#!/usr/bin/env python3
"""
리팩터링된 통합 Diart 화자 분리 시스템
- audio/, stt/ 폴더의 최적화된 구현을 기반으로 함
- 안정적인 성능과 높은 정확도를 제공
"""
import sys
import os
import time
import signal
import threading
from datetime import datetime
from pathlib import Path
import numpy as np
from typing import Optional, List, Dict, Tuple
import queue
import gc

# Audio processing
import torch
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel

# Diart components
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import FileAudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow, Segment

# Rich for beautiful console output
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

# Import optimized components (fallback if not available)
try:
    from audio.audio_processor import AudioProcessor
    from stt.whisper_processor import WhisperProcessor
    from stt.diart_processor import DiartProcessor as BaseDiartProcessor
except ImportError:
    # Fallback implementations
    AudioProcessor = None
    WhisperProcessor = None
    BaseDiartProcessor = None

class StableAudioProcessor:
    """안정적인 오디오 전처리기"""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """오디오 정규화"""
        if len(audio) == 0:
            return audio
        
        # float32로 변환
        audio = audio.astype(np.float32)
        
        # DC 오프셋 제거
        audio = audio - np.mean(audio)
        
        # RMS 기반 정규화 (피크 정규화보다 안정적)
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > 0:
            # 적정 레벨로 정규화 (-20dB)
            target_rms = 0.1
            audio = audio * (target_rms / rms)
            
            # 클리핑 방지
            max_val = np.max(np.abs(audio))
            if max_val > 0.95:
                audio = audio * (0.95 / max_val)
        
        return audio
    
    def apply_preemphasis(self, audio: np.ndarray, alpha: float = 0.97) -> np.ndarray:
        """프리엠파시스 필터 (고주파 강조)"""
        return np.append(audio[0], audio[1:] - alpha * audio[:-1])
    
    def detect_speech_activity(self, audio: np.ndarray, threshold: float = 0.01) -> bool:
        """음성 활동 감지"""
        if len(audio) == 0:
            return False
        
        # RMS 에너지 계산
        rms = np.sqrt(np.mean(audio ** 2))
        
        # 제로 크로싱 비율 계산 (음성 특성)
        zero_crossings = np.sum(np.diff(np.sign(audio)) != 0) / len(audio)
        
        # 스펙트럴 중심 계산 (간단한 버전)
        fft = np.abs(np.fft.rfft(audio))
        freqs = np.linspace(0, self.sample_rate/2, len(fft))
        spectral_centroid = np.sum(freqs * fft) / np.sum(fft) if np.sum(fft) > 0 else 0
        
        # 복합 조건으로 음성 판단
        return (rms > threshold and 
                0.01 < zero_crossings < 0.3 and 
                100 < spectral_centroid < 4000)

class StableWhisperProcessor:
    """안정적인 Whisper 음성 인식기"""
    
    def __init__(self, model_size: str = "small", device: str = "auto"):
        self.model_size = model_size
        self.console = Console()
        
        # 컨텍스트 관리
        self.context_buffer = ""
        self.max_context_length = 150
        
        # 성능 통계
        self.processing_times = []
        
        # 디바이스 설정
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
                self.compute_type = "float16"
            else:
                self.device = "cpu"
                self.compute_type = "int8"
        else:
            self.device = device
            self.compute_type = "float16" if device == "cuda" else "int8"
        
        self._load_model()
    
    def _load_model(self):
        """모델 로드"""
        self.console.print(f"[yellow]🤖 Whisper {self.model_size} 로딩 중... ({self.device})[/yellow]")
        
        try:
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=0,  # 자동 최적화
                num_workers=1   # 실시간 처리용
            )
            self.console.print("[green]✅ Whisper 로딩 완료![/green]")
            
        except Exception as e:
            self.console.print(f"[red]❌ Whisper 로딩 실패: {e}[/red]")
            raise
    
    def transcribe(self, audio: np.ndarray) -> Tuple[str, Dict]:
        """안정적인 음성 인식"""
        start_time = time.time()
        
        try:
            # 오디오 검증
            if len(audio) == 0 or np.max(np.abs(audio)) < 0.005:
                return "", {"confidence": 0.0, "segments": []}
            
            # 오디오 전처리
            audio = audio.astype(np.float32)
            
            # 컨텍스트 준비
            initial_prompt = self._get_context() if self.context_buffer else None
            
            # Whisper 음성 인식 (안정적인 설정)
            segments, info = self.model.transcribe(
                audio,
                language="ko",
                task="transcribe",
                
                # VAD 설정 (보수적)
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 300,
                    "speech_pad_ms": 400
                },
                
                # 품질 우선 설정
                beam_size=3,            # 정확도와 속도의 균형
                best_of=3,              # 여러 후보 중 최선 선택
                temperature=0.1,        # 일관성 우선
                
                # 컨텍스트 활용
                condition_on_previous_text=True,
                initial_prompt=initial_prompt,
                
                # 품질 필터
                compression_ratio_threshold=2.4,
                logprob_threshold=-1.0,
                no_speech_threshold=0.6,
                
                # 타임스탬프
                word_timestamps=False   # 속도 우선
            )
            
            # 결과 처리
            text_parts = []
            segment_info = []
            
            for segment in segments:
                text = segment.text.strip()
                duration = segment.end - segment.start
                
                # 품질 필터
                if (duration >= 0.3 and 
                    len(text) > 0 and 
                    not text.startswith("[") and  # Whisper 특수 토큰 제외
                    len(text.split()) >= 1):      # 최소 단어 수
                    
                    text_parts.append(text)
                    segment_info.append({
                        "text": text,
                        "start": segment.start,
                        "end": segment.end,
                        "confidence": max(0.0, min(1.0, (segment.avg_logprob + 1.0) / 2.0))
                    })
            
            final_text = " ".join(text_parts).strip()
            
            # 컨텍스트 업데이트
            if final_text:
                self._update_context(final_text)
            
            # 성능 기록
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            
            # 결과 반환
            avg_confidence = np.mean([s["confidence"] for s in segment_info]) if segment_info else 0.5
            
            return final_text, {
                "confidence": avg_confidence,
                "segments": segment_info,
                "processing_time": processing_time,
                "language": info.language,
                "language_probability": info.language_probability
            }
            
        except Exception as e:
            self.console.print(f"[red]❌ 음성 인식 오류: {e}[/red]")
            return "", {"confidence": 0.0, "error": str(e)}
    
    def _get_context(self) -> str:
        """컨텍스트 반환"""
        if len(self.context_buffer) <= self.max_context_length:
            return self.context_buffer
        
        # 적절한 위치에서 자르기
        context = self.context_buffer[-self.max_context_length:]
        space_idx = context.find(' ')
        if space_idx > 20:  # 최소 20자는 유지
            context = context[space_idx+1:]
        
        return context
    
    def _update_context(self, text: str):
        """컨텍스트 업데이트"""
        if self.context_buffer:
            self.context_buffer += " " + text
        else:
            self.context_buffer = text
        
        # 길이 제한
        if len(self.context_buffer) > self.max_context_length * 2:
            self.context_buffer = self._get_context()

class StableDiartProcessor:
    """안정적인 화자 분리 프로세서"""
    
    def __init__(self, num_speakers: Optional[int] = None):
        self.num_speakers = num_speakers
        self.console = Console()
        self.processing_times = []
        
        self._load_model()
    
    def _load_model(self):
        """모델 로드"""
        self.console.print("[yellow]🎯 화자 분리 모델 로딩 중...[/yellow]")
        
        try:
            # 안정적인 설정
            if self.num_speakers:
                # 화자 수가 지정된 경우 - 보수적 설정
                config = SpeakerDiarizationConfig(
                    duration=5.0,
                    step=0.5,
                    latency="min",
                    tau_active=0.7,
                    rho_update=0.1,
                    delta_new=0.8,
                    sample_rate=16000
                )
            else:
                # 자동 감지 - 민감한 설정
                config = SpeakerDiarizationConfig(
                    duration=5.0,
                    step=0.5,
                    latency="min",
                    tau_active=0.6,
                    rho_update=0.2,
                    delta_new=0.7,
                    sample_rate=16000
                )
            
            self.model = SpeakerDiarization(config)
            
            # GPU 가속
            if torch.cuda.is_available():
                try:
                    self.model.to(torch.device("cuda"))
                    self.console.print("[green]✅ 화자 분리 모델 로딩 완료! (GPU)[/green]")
                except:
                    self.console.print("[green]✅ 화자 분리 모델 로딩 완료! (CPU)[/green]")
            else:
                self.console.print("[green]✅ 화자 분리 모델 로딩 완료! (CPU)[/green]")
                
        except Exception as e:
            self.console.print(f"[red]❌ 화자 분리 모델 로딩 실패: {e}[/red]")
            raise
    
    def process_audio(self, audio: np.ndarray) -> Tuple[Annotation, Dict]:
        """오디오 화자 분리"""
        start_time = time.time()
        
        try:
            # 오디오 검증
            if len(audio) == 0 or np.max(np.abs(audio)) < 0.01:
                return Annotation(), {"error": "insufficient_audio"}
            
            # SlidingWindowFeature 생성
            audio = audio.astype(np.float32)
            if audio.ndim == 1:
                audio = audio.reshape(1, -1)
            
            window = SlidingWindow(duration=5.0, step=0.5, start=0.0)
            features = SlidingWindowFeature(audio, window)
            
            # 화자 분리 수행
            diarization = self.model(features)
            
            # 후처리 - 인접 세그먼트 병합
            diarization = diarization.support(collar=0.1)
            
            # 메타데이터 생성
            metadata = {
                "num_speakers": len(diarization.labels()),
                "duration": len(audio[0]) / 16000,
                "segments": []
            }
            
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                metadata["segments"].append({
                    "start": segment.start,
                    "end": segment.end,
                    "speaker": int(speaker.split("speaker")[1]),
                    "duration": segment.duration
                })
            
            # 성능 기록
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            
            return diarization, metadata
            
        except Exception as e:
            self.console.print(f"[red]❌ 화자 분리 오류: {e}[/red]")
            return Annotation(), {"error": str(e)}
    
    def get_dominant_speaker(self, diarization: Annotation) -> int:
        """주요 화자 반환"""
        if not diarization.labels():
            return 0
        
        if len(diarization.labels()) == 1:
            return int(list(diarization.labels())[0].split("speaker")[1])
        
        # 가장 많이 말한 화자 찾기
        durations = {}
        for speaker in diarization.labels():
            durations[speaker] = diarization.label_duration(speaker)
        
        dominant = max(durations, key=durations.get)
        return int(dominant.split("speaker")[1])

class BeautifulTerminal:
    """개선된 터미널 출력"""
    
    def __init__(self):
        self.console = Console()
        self.speaker_colors = {}
        self.current_text = []
        self.start_time = None
        
        # 화자별 색상
        self.colors = [
            "bright_red", "bright_green", "bright_blue", 
            "bright_magenta", "bright_cyan", "bright_yellow"
        ]
    
    def print_header(self, mode: str, model: str, speakers: Optional[int] = None):
        """헤더 출력"""
        self.console.clear()
        self.start_time = time.time()
        
        self.console.print("", style="bold")
        self.console.print("🎤 리팩터링된 Diart 화자 분리 시스템", style="bold blue", justify="center")
        self.console.print("=" * 60, style="dim")
        self.console.print(f"📍 모드: [bold]{mode}[/bold]")
        self.console.print(f"🤖 모델: [bold]{model}[/bold]")
        self.console.print(f"👥 화자: [bold]{speakers or 'Auto'}[/bold]")
        self.console.print(f"⏰ 시작: [bold]{datetime.now().strftime('%H:%M:%S')}[/bold]")
        self.console.print("💡 종료: Ctrl+C", style="dim")
        self.console.print("=" * 60, style="dim")
        self.console.print()
    
    def add_text(self, speaker_id: int, text: str):
        """텍스트 추가 (자연스러운 출력)"""
        if not text.strip():
            return
        
        # 화자 색상 할당
        if speaker_id not in self.speaker_colors:
            color_idx = len(self.speaker_colors) % len(self.colors)
            self.speaker_colors[speaker_id] = self.colors[color_idx]
        
        color = self.speaker_colors[speaker_id]
        
        # 화자 변경 시 새 줄
        if (self.current_text and 
            self.current_text[-1][0] != speaker_id):
            self.console.print()
        
        # 텍스트 출력
        self.console.print(text, style=color, end=" ")
        
        # 내부 저장
        self.current_text.append((speaker_id, text))
    
    def print_footer(self):
        """푸터 출력"""
        duration = time.time() - self.start_time if self.start_time else 0
        
        self.console.print("\\n")
        self.console.print("=" * 60, style="dim")
        self.console.print("📊 처리 완료", style="bold green")
        self.console.print(f"⏱️  총 시간: {duration:.1f}초")
        self.console.print(f"👥 화자 수: {len(self.speaker_colors)}명")
        self.console.print(f"📝 세그먼트: {len(self.current_text)}개")
        self.console.print("=" * 60, style="dim")
    
    def get_plain_text(self) -> str:
        """색상 없는 텍스트 반환"""
        if not self.current_text:
            return ""
        
        result = []
        current_speaker = None
        current_line = []
        
        for speaker_id, text in self.current_text:
            if current_speaker != speaker_id:
                if current_line:
                    result.append(" ".join(current_line))
                    current_line = []
                current_speaker = speaker_id
            
            current_line.append(text)
        
        if current_line:
            result.append(" ".join(current_line))
        
        return "\\n".join(result)

class RefactoredDiartSystem:
    """리팩터링된 통합 시스템"""
    
    def __init__(self):
        self.console = Console()
        self.terminal = BeautifulTerminal()
        
        # 프로세서들
        self.audio_processor = StableAudioProcessor()
        self.whisper_processor = None
        self.diart_processor = None
        
        # 상태
        self.is_running = False
        self.stop_event = threading.Event()
        
        # 시그널 핸들러
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """종료 시그널 처리"""
        self.console.print("\\n[yellow]🛑 종료 신호 감지...[/yellow]")
        self.stop_processing()
    
    def get_user_config(self) -> Dict:
        """사용자 설정 입력"""
        self.console.clear()
        self.console.print("🎤 리팩터링된 Diart 설정", style="bold blue", justify="center")
        self.console.print("=" * 50, style="dim")
        
        # 입력 모드
        self.console.print("\\n📍 입력 모드:")
        self.console.print("  1. 파일 (data1.wav)")
        self.console.print("  2. 마이크 실시간")
        
        mode_choice = self.console.input("\\n선택 (1/2) [dim][기본값: 1][/dim]: ").strip() or "1"
        
        # 모델 크기
        self.console.print("\\n🤖 Whisper 모델:")
        models = {
            "1": ("tiny", "가장 빠름"),
            "2": ("base", "빠름"),
            "3": ("small", "균형 [추천]"),
            "4": ("medium", "정확"),
            "5": ("large", "가장 정확")
        }
        
        for k, (name, desc) in models.items():
            self.console.print(f"  {k}. {name} - {desc}")
        
        model_choice = self.console.input("\\n선택 (1-5) [dim][기본값: 3][/dim]: ").strip() or "3"
        model_size = models.get(model_choice, ("small", ""))[0]
        
        # 화자 수
        speakers_input = self.console.input("\\n👥 화자 수 [dim][기본값: 자동][/dim]: ").strip()
        try:
            num_speakers = int(speakers_input) if speakers_input else None
        except ValueError:
            num_speakers = None
        
        return {
            "mode": "file" if mode_choice == "1" else "microphone",
            "model_size": model_size,
            "num_speakers": num_speakers
        }
    
    def initialize_models(self, config: Dict) -> bool:
        """모델 초기화"""
        try:
            # Whisper 초기화
            self.whisper_processor = StableWhisperProcessor(config["model_size"])
            
            # Diart 초기화
            self.diart_processor = StableDiartProcessor(config["num_speakers"])
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 모델 초기화 실패: {e}[/red]")
            return False
    
    def process_file(self, file_path: str, config: Dict) -> bool:
        """파일 처리"""
        try:
            # 파일 정보
            info = sf.info(file_path)
            self.console.print(f"[dim]📁 {file_path} ({info.duration:.1f}초, {info.samplerate}Hz)[/dim]")
            
            # 오디오 로드
            audio, sr = sf.read(file_path)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            
            # 모노로 변환
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            
            # 청크 단위로 처리
            chunk_duration = 3.0  # 3초 청크
            chunk_samples = int(16000 * chunk_duration)
            overlap_samples = int(chunk_samples * 0.3)  # 30% 오버랩
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=self.console
            ) as progress:
                
                task = progress.add_task("처리 중...", total=len(audio))
                
                for i in range(0, len(audio) - chunk_samples, chunk_samples - overlap_samples):
                    if self.stop_event.is_set():
                        break
                    
                    # 청크 추출
                    chunk = audio[i:i + chunk_samples]
                    
                    # 오디오 전처리
                    processed_audio = self.audio_processor.normalize_audio(chunk)
                    
                    # 음성 활동 감지
                    if not self.audio_processor.detect_speech_activity(processed_audio):
                        progress.update(task, advance=len(chunk))
                        continue
                    
                    # 화자 분리
                    diarization, diart_meta = self.diart_processor.process_audio(processed_audio)
                    
                    if diarization_timeline := diarization.get_timeline():
                        if diarization_timeline.duration() > 0:
                            # 음성 인식
                            text, whisper_meta = self.whisper_processor.transcribe(processed_audio)
                            
                            if text:
                                # 화자 식별
                                speaker_id = self.diart_processor.get_dominant_speaker(diarization)
                                
                                # 출력
                                self.terminal.add_text(speaker_id, text)
                    
                    progress.update(task, advance=len(chunk))
                    time.sleep(0.01)  # CPU 부하 감소
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 파일 처리 오류: {e}[/red]")
            return False
    
    def process_microphone(self, config: Dict) -> bool:
        """마이크 처리"""
        try:
            self.console.print("[yellow]🎤 마이크 처리는 향후 구현 예정[/yellow]")
            return False
            
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 처리 오류: {e}[/red]")
            return False
    
    def start_processing(self, config: Dict) -> bool:
        """처리 시작"""
        if not self.initialize_models(config):
            return False
        
        self.is_running = True
        
        try:
            # 헤더 출력
            mode_name = "파일 처리" if config["mode"] == "file" else "실시간 마이크"
            self.terminal.print_header(mode_name, config["model_size"], config["num_speakers"])
            
            # 처리 시작
            if config["mode"] == "file":
                success = self.process_file("data1.wav", config)
            else:
                success = self.process_microphone(config)
            
            return success
            
        except KeyboardInterrupt:
            self.console.print("\\n[yellow]사용자 중단[/yellow]")
            return True
        except Exception as e:
            self.console.print(f"\\n[red]❌ 처리 오류: {e}[/red]")
            return False
        finally:
            self.stop_processing()
    
    def stop_processing(self):
        """처리 중단"""
        self.is_running = False
        self.stop_event.set()
        gc.collect()
    
    def save_results(self) -> Optional[str]:
        """결과 저장"""
        text_content = self.terminal.get_plain_text()
        if not text_content:
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"refactored_diart_result_{timestamp}.txt"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\\n")
                f.write("리팩터링된 Diart 화자 분리 결과\\n")
                f.write(f"생성 시간: {datetime.now()}\\n")
                f.write("=" * 50 + "\\n\\n")
                f.write(text_content)
                f.write("\\n\\n" + "=" * 50)
            
            return filename
            
        except Exception as e:
            self.console.print(f"[red]❌ 저장 실패: {e}[/red]")
            return None

def main():
    """메인 함수"""
    system = RefactoredDiartSystem()
    
    try:
        # 설정 입력
        config = system.get_user_config()
        
        # 처리 시작
        success = system.start_processing(config)
        
        if success:
            # 결과 출력
            system.terminal.print_footer()
            
            # 저장 여부 확인
            if system.console.input("\\n💾 결과 저장? (y/N): ").strip().lower() in ['y', 'yes']:
                filename = system.save_results()
                if filename:
                    system.console.print(f"[green]✅ 저장됨: {filename}[/green]")
            
            system.console.print("\\n[bold green]🎉 처리 완료![/bold green]")
        else:
            system.console.print("\\n[red]❌ 처리 실패[/red]")
            
    except KeyboardInterrupt:
        system.console.print("\\n[yellow]👋 종료[/yellow]")
    except Exception as e:
        system.console.print(f"\\n[red]❌ 오류: {e}[/red]")

if __name__ == "__main__":
    main()