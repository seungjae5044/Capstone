#!/usr/bin/env python3
"""
Faster-Whisper 실시간 Speech-to-Text 시스템
Apple Silicon MacBook Air 최적화 (4배 빠른 성능!)

필요한 라이브러리 설치:
pip install faster-whisper sounddevice numpy rich rx

또는:  
conda install -c conda-forge sounddevice numpy
pip install faster-whisper rich rx
"""

import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import threading
import queue
import time
from rx import Observable, operators as ops
from rich.console import Console
from rich.text import Text
from rich.live import Live
from rich.panel import Panel
import sys
import warnings

# 경고 메시지 숨기기
warnings.filterwarnings("ignore")

class RealtimeFasterWhisper:
    def __init__(self, model_size="base", sample_rate=16000, chunk_duration=3.0):
        """
        Faster-Whisper 실시간 STT 초기화
        
        Args:
            model_size: whisper 모델 크기 ("tiny", "base", "small", "medium", "large-v3")
            sample_rate: 샘플링 레이트 (Hz)
            chunk_duration: 오디오 청크 길이 (초)
                - 짧음 (1-2초): 빠른 응답, 정확도 보통
                - 보통 (3-4초): 균형잡힌 성능 [권장]
                - 길음 (5-8초): 높은 정확도, 느린 응답
        """
        self.console = Console()
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        
        # 오디오 버퍼와 큐
        self.audio_queue = queue.Queue()
        self.text_buffer = []
        self.is_recording = False
        
        # Faster-Whisper 모델 로드
        self.console.print(f"[yellow]Faster-Whisper 모델 로딩 중... ({model_size})[/yellow]")
        
        # Apple Silicon 최적화 설정
        self.model = WhisperModel(
            model_size, 
            device="cpu",  # Apple Silicon에서는 CPU가 더 안정적
            compute_type="int8",  # 메모리 절약 및 속도 향상
            cpu_threads=0,  # 자동으로 최적 스레드 수 설정
            num_workers=1  # 실시간 처리용
        )
        
        self.console.print("[green]Faster-Whisper 모델 로딩 완료! 🚀[/green]")
        
        # 실시간 텍스트 표시용
        self.current_text = ""
        self.full_transcript = []
        
        # 성능 측정용
        self.processing_times = []
        self.total_audio_processed = 0
        
    def audio_callback(self, indata, frames, time, status):
        """오디오 입력 콜백"""
        if status:
            self.console.print(f"[red]오디오 상태 오류: {status}[/red]")
        
        if self.is_recording:
            # 모노 채널로 변환 및 정규화
            audio_data = indata[:, 0] if indata.ndim > 1 else indata
            self.audio_queue.put(audio_data.copy())
    
    def process_audio_chunk(self, audio_chunk):
        """오디오 청크를 텍스트로 변환 (Faster-Whisper)"""
        start_time = time.time()
        
        try:
            # float32로 변환 및 정규화
            audio_float32 = audio_chunk.astype(np.float32)
            
            # 음성이 있는지 간단한 체크 (음량 기반)
            if np.max(np.abs(audio_float32)) < 0.01:
                return ""
            
            # Faster-Whisper로 변환 (청크 길이에 따른 최적화)
            segments, info = self.model.transcribe(
                audio_float32,
                language="ko",  # 한국어 명시적 지정
                task="transcribe",
                vad_filter=True,  # 음성 활동 감지 필터 (노이즈 제거)
                vad_parameters=dict(
                    min_silence_duration_ms=300 if self.chunk_duration < 3.0 else 500
                ),
                temperature=0.0,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
                condition_on_previous_text=self.chunk_duration >= 4.0,  # 긴 청크에서만 문맥 사용
                beam_size=1 if self.chunk_duration < 3.0 else 2,  # 긴 청크에서 beam_size 증가
                best_of=1 if self.chunk_duration < 4.0 else 2
            )
            
            # 세그먼트에서 텍스트 추출
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
            
            text = " ".join(text_parts)
            
            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_audio_processed += self.chunk_duration
            
            return text if text else ""
            
        except Exception as e:
            self.console.print(f"[red]변환 오류: {e}[/red]")
            return ""
    
    def audio_processing_thread(self):
        """오디오 처리 스레드"""
        audio_buffer = np.array([])
        
        while self.is_recording:
            try:
                # 큐에서 오디오 데이터 가져오기
                if not self.audio_queue.empty():
                    chunk = self.audio_queue.get_nowait()
                    audio_buffer = np.concatenate([audio_buffer, chunk])
                    
                    # 충분한 길이가 모이면 처리
                    if len(audio_buffer) >= self.chunk_samples:
                        # 처리할 청크 추출
                        process_chunk = audio_buffer[:self.chunk_samples]
                        # 오버랩 비율을 청크 길이에 따라 조정
                        overlap_ratio = 0.5 if self.chunk_duration >= 4.0 else 0.3
                        overlap_samples = int(self.chunk_samples * overlap_ratio)
                        audio_buffer = audio_buffer[self.chunk_samples - overlap_samples:]
                        
                        # 텍스트 변환
                        text = self.process_audio_chunk(process_chunk)
                        
                        if text:
                            self.current_text = text
                            self.full_transcript.append(text)
                
                time.sleep(0.05)  # 더 빠른 응답을 위해 줄임
                
            except queue.Empty:
                time.sleep(0.05)
            except Exception as e:
                self.console.print(f"[red]처리 오류: {e}[/red]")
    
    def get_performance_stats(self):
        """성능 통계 계산"""
        if not self.processing_times:
            return ""
        
        avg_time = np.mean(self.processing_times[-10:])  # 최근 10개 평균
        rtf = avg_time / self.chunk_duration if self.chunk_duration > 0 else 0  # Real-time factor
        
        return f"처리시간: {avg_time:.2f}s | RTF: {rtf:.2f}x | 총 처리: {self.total_audio_processed:.1f}s"
    
    def create_display_panel(self):
        """실시간 표시용 패널 생성"""
        # 최근 텍스트들 표시
        recent_texts = self.full_transcript[-5:] if len(self.full_transcript) > 5 else self.full_transcript
        
        content = ""
        if recent_texts:
            content += "\n".join(recent_texts)
        
        if self.current_text:
            content += f"\n\n[bold yellow]🎤 실시간: {self.current_text}[/bold yellow]"
        
        # 성능 정보 추가
        perf_stats = self.get_performance_stats()
        if perf_stats:
            content += f"\n\n[dim]{perf_stats}[/dim]"
        
        if not content:
            content = "[dim]음성을 기다리는 중... 🎧[/dim]"
        
        return Panel(
            content,
            title="🚀 Faster-Whisper 실시간 음성 인식",
            border_style="bright_green",
            padding=(1, 2)
        )
    
    def start_recording(self):
        """녹음 시작"""
        self.console.print("[green]🚀 Faster-Whisper 실시간 음성 인식을 시작합니다![/green]")
        self.console.print("[yellow]💡 Tip: 원본 Whisper보다 최대 4배 빠른 성능![/yellow]")
        self.console.print("[yellow]Ctrl+C를 눌러 종료하세요.[/yellow]")
        
        self.is_recording = True
        
        # 오디오 처리 스레드 시작
        processing_thread = threading.Thread(target=self.audio_processing_thread)
        processing_thread.daemon = True
        processing_thread.start()
        
        # 오디오 스트림 시작
        with sd.InputStream(
            callback=self.audio_callback,
            channels=1,
            samplerate=self.sample_rate,
            blocksize=1024,
            dtype=np.float32
        ):
            try:
                # 실시간 디스플레이
                with Live(self.create_display_panel(), refresh_per_second=6) as live:
                    while self.is_recording:
                        live.update(self.create_display_panel())
                        time.sleep(1/6)  # 더 부드러운 업데이트
                        
            except KeyboardInterrupt:
                self.stop_recording()
    
    def stop_recording(self):
        """녹음 중지"""
        self.is_recording = False
        self.console.print("\n[red]녹음을 중지했습니다.[/red]")
        
        # 성능 통계 출력
        if self.processing_times:
            avg_time = np.mean(self.processing_times)
            min_time = np.min(self.processing_times)
            max_time = np.max(self.processing_times)
            total_chunks = len(self.processing_times)
            rtf_avg = avg_time / self.chunk_duration
            
            self.console.print(f"\n[bold cyan]📊 성능 통계:[/bold cyan]")
            self.console.print(f"• 평균 처리 시간: {avg_time:.2f}초")
            self.console.print(f"• 최소/최대 처리 시간: {min_time:.2f}s / {max_time:.2f}s")
            self.console.print(f"• Real-Time Factor: {rtf_avg:.2f}x ({'실시간보다 빠름' if rtf_avg < 1.0 else '실시간보다 느림'})")
            self.console.print(f"• 총 처리 청크: {total_chunks}개")
            self.console.print(f"• 총 오디오 처리: {self.total_audio_processed:.1f}초")
        
        # 전체 결과 출력
        if self.full_transcript:
            self.console.print("\n[bold blue]📝 전체 변환 결과:[/bold blue]")
            full_text = " ".join(self.full_transcript)
            self.console.print(Panel(full_text, title="변환된 텍스트", border_style="green"))
        else:
            self.console.print("[yellow]변환된 텍스트가 없습니다.[/yellow]")

def main():
    """메인 함수"""
    console = Console()
    
    # 환영 메시지
    console.print(Panel(
        "[bold green]🚀 Faster-Whisper 실시간 STT 시스템[/bold green]\n"
        "Apple Silicon MacBook Air 최적화\n\n"
        "[yellow]• 속도: 원본 Whisper 대비 최대 4배 빠름 ⚡[/yellow]\n"
        "[yellow]• 메모리: INT8 양자화로 메모리 사용량 절약 💾[/yellow]\n"
        "[yellow]• 언어: 한국어 완벽 지원 🇰🇷[/yellow]\n"
        "[yellow]• 품질: 원본과 동일한 정확도 유지 ✨[/yellow]",
        title="🎤 Faster-Whisper STT",
        border_style="cyan"
    ))
    
    try:
        # 모델 크기 선택
        console.print("\n[bold]모델 크기를 선택하세요:[/bold]")
        console.print("1. tiny (초고속, 기본 정확도)")
        console.print("2. base (빠름, 좋은 정확도) [권장]")
        console.print("3. small (보통, 높은 정확도)")
        console.print("4. medium (느림, 매우 높은 정확도)")
        console.print("5. large-v3 (가장 느림, 최고 정확도)")
        
        choice = input("\n선택 (1-5, 기본값 2): ").strip()
        
        model_map = {
            "1": "tiny", 
            "2": "base", 
            "3": "small", 
            "4": "medium", 
            "5": "large-v3"
        }
        model_size = model_map.get(choice, "base")
        
        # 청크 길이 선택
        console.print(f"\n[bold]청크 길이를 선택하세요 (모델: {model_size}):[/bold]")
        console.print("1. 빠른 응답 (2초) - 실시간성 우선")
        console.print("2. 균형 (4초) - 응답속도와 정확도 균형 [권장]")
        console.print("3. 높은 정확도 (6초) - 정확도 우선")
        console.print("4. 최고 정확도 (8초) - 최대 정확도, 느린 응답")
        
        chunk_choice = input("\n선택 (1-4, 기본값 2): ").strip()
        
        chunk_map = {
            "1": 2.0,
            "2": 4.0, 
            "3": 6.0,
            "4": 8.0
        }
        chunk_duration = chunk_map.get(chunk_choice, 4.0)
        
        console.print(f"\n[green]설정 완료: {model_size} 모델, {chunk_duration}초 청크[/green]")
        
        # STT 시스템 초기화 및 시작
        stt = RealtimeFasterWhisper(
            model_size=model_size, 
            chunk_duration=chunk_duration
        )
        stt.start_recording()
        
    except KeyboardInterrupt:
        console.print("\n[red]프로그램을 종료합니다.[/red]")
    except Exception as e:
        console.print(f"[red]오류 발생: {e}[/red]")
        console.print("[yellow]문제 해결 팁:[/yellow]")
        console.print("1. 마이크 권한을 확인하세요")
        console.print("2. faster-whisper 설치: pip install faster-whisper")
        console.print("3. 오디오 디바이스가 제대로 연결되었는지 확인하세요")
        sys.exit(1)

if __name__ == "__main__":
    main()