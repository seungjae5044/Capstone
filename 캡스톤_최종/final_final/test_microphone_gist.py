#!/usr/bin/env python3
"""
Gist 예제를 참고한 MicrophoneAudioSource 테스트
- https://gist.github.com/juanmc2005/ed6413e697e176cb36a149d8c40a3a5b 방식 사용
"""
import sys
import time
import signal
import threading
from datetime import datetime
import numpy as np
import sounddevice as sd
from rich.console import Console
import traceback

# Diart 관련
from diart.sources import MicrophoneAudioSource
from diart import SpeakerDiarization, SpeakerDiarizationConfig
import diart.operators as dops
import rx.operators as ops
from pyannote.core import SlidingWindowFeature

console = Console()

def concat(chunks, collar=0.05):
    """Gist에서 가져온 concat 함수"""
    if not chunks:
        return None, None
    
    first_annotation = chunks[0][0]
    first_waveform = chunks[0][1]
    
    from pyannote.core import Annotation, SlidingWindow
    annotation = Annotation(uri=first_annotation.uri)
    data = []
    
    for ann, wav in chunks:
        annotation.update(ann)
        data.append(wav.data)
    
    annotation = annotation.support(collar)
    
    window = SlidingWindow(
        first_waveform.sliding_window.duration,
        first_waveform.sliding_window.step,
        first_waveform.sliding_window.start,
    )
    
    data = np.concatenate(data, axis=0)
    return annotation, SlidingWindowFeature(data, window)

class MicrophoneTestGist:
    def __init__(self):
        self.console = Console()
        self.is_running = False
        self.source = None
        self.chunk_count = 0
        
        # 시그널 핸들러
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """종료 시그널 처리"""
        self.console.print("\n[yellow]🛑 종료 신호 감지...[/yellow]")
        self.stop_test()
    
    def select_microphone(self):
        """마이크 장치 선택"""
        try:
            # 사용 가능한 오디오 장치 목록
            devices = sd.query_devices()
            input_devices = []
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    input_devices.append((i, device))
            
            if not input_devices:
                self.console.print("[red]❌ 입력 장치를 찾을 수 없습니다[/red]")
                return None
            
            # 장치 목록 출력
            self.console.print("\n🎤 사용 가능한 마이크 장치:")
            self.console.print("  0. 기본 장치")
            
            for idx, (device_id, device) in enumerate(input_devices):
                channels = device['max_input_channels']
                sample_rate = int(device['default_samplerate'])
                self.console.print(f"  {idx+1}. {device['name']} ({channels}ch, {sample_rate}Hz)")
            
            # 사용자 선택
            while True:
                try:
                    choice = self.console.input(f"\n선택 (0-{len(input_devices)}) [기본값: 0]: ").strip()
                    if not choice:
                        choice = "0"
                    
                    choice_idx = int(choice)
                    if choice_idx == 0:
                        return None  # 기본 장치
                    elif 1 <= choice_idx <= len(input_devices):
                        device_id, device = input_devices[choice_idx - 1]
                        self.console.print(f"[green]✅ 선택됨: {device['name']}[/green]")
                        return device_id
                    else:
                        self.console.print("[red]❌ 잘못된 선택입니다[/red]")
                        
                except (ValueError, EOFError, KeyboardInterrupt):
                    self.console.print("[yellow]기본 장치를 사용합니다[/yellow]")
                    return None
            
        except Exception as e:
            self.console.print(f"[red]❌ 장치 선택 오류: {e}[/red]")
            return None
    
    def test_microphone_gist_style(self, device_id):
        """Gist 스타일 MicrophoneAudioSource 테스트"""
        try:
            self.console.print("\n[blue]🎤 Gist 스타일 MicrophoneAudioSource 테스트[/blue]")
            self.console.print("=" * 60)
            
            # 설정 (gist와 유사)
            sample_rate = 16000
            
            # 화자 분리 설정
            config = SpeakerDiarizationConfig(
                duration=5,
                step=0.5,
                latency="min",
                tau_active=0.5,
                rho_update=0.1,
                delta_new=0.57
            )
            dia = SpeakerDiarization(config)
            
            # MicrophoneAudioSource 생성
            self.console.print(f"[yellow]📡 MicrophoneAudioSource 생성 중... (장치: {device_id or '기본'})[/yellow]")
            self.source = MicrophoneAudioSource(sample_rate, device=device_id)
            self.console.print("[green]✅ MicrophoneAudioSource 생성 완료[/green]")
            
            # 소스 정보
            self.console.print(f"[dim]🔍 소스 정보:[/dim]")
            self.console.print(f"[dim]   - 샘플레이트: {self.source.sample_rate}[/dim]")
            self.console.print(f"[dim]   - 블록 크기: {getattr(self.source, 'block_size', 'N/A')}[/dim]")
            
            # 단순한 출력 함수 (gist 스타일)
            def simple_output(transcription):
                if transcription:
                    self.chunk_count += 1
                    self.console.print(f"[green]🎤 #{self.chunk_count:3d}: {transcription}[/green]")
                else:
                    self.console.print(f"[dim]🔇 빈 결과[/dim]")
            
            # 더 간단한 ASR 대체 함수
            def simple_asr(diarization, waveform):
                """간단한 음성 인식 대체 함수"""
                if diarization and waveform:
                    speakers = list(diarization.labels())
                    if speakers:
                        return f"화자 {len(speakers)}명 감지됨 - 오디오 길이: {waveform.sliding_window.duration:.2f}초"
                return "음성 활동 감지됨"
            
            # Gist 스타일 파이프라인 구성
            self.console.print("[yellow]🔧 파이프라인 구성 중...[/yellow]")
            
            stream = self.source.stream.pipe(
                # 오디오 스트림 재배열 (중요!)
                dops.rearrange_audio_stream(config.duration, config.step, sample_rate),
                # 배치로 묶기
                ops.buffer_with_count(count=int(config.duration // config.step)),
                # 화자 분리
                ops.map(dia),
                # 청크 결합
                ops.map(concat),
                # 유효한 결과만 필터
                ops.filter(lambda ann_wav: ann_wav and ann_wav[0] and ann_wav[0].get_timeline().duration() > 0),
                # 간단한 ASR
                ops.starmap(simple_asr),
                # 결과 출력
                ops.map(simple_output),
            ).subscribe(
                on_next=lambda x: None,  # simple_output에서 이미 처리
                on_error=lambda e: self.console.print(f"[red]❌ 파이프라인 오류: {e}[/red]")
            )
            
            self.console.print("[green]✅ 파이프라인 구성 완료[/green]")
            
            self.console.print("\n[green]🟢 테스트 시작 - 말해보세요![/green]")
            self.console.print("[dim]💡 종료: Ctrl+C[/dim]")
            self.console.print("-" * 60)
            
            self.is_running = True
            
            # Gist 방식: 파이프라인 구성 후 read() 호출
            self.console.print("[yellow]🎯 Listening...[/yellow]")
            
            # 별도 스레드에서 read() 실행
            def read_func():
                try:
                    self.source.read()
                except Exception as e:
                    self.console.print(f"[red]❌ read() 오류: {e}[/red]")
                    traceback.print_exc()
            
            read_thread = threading.Thread(target=read_func)
            read_thread.daemon = True
            read_thread.start()
            
            # 메인 루프
            timeout_count = 0
            while self.is_running:
                time.sleep(1)
                timeout_count += 1
                
                # 10초마다 상태 출력
                if timeout_count % 10 == 0:
                    self.console.print(f"[blue]⏳ {timeout_count}초 경과 - 처리된 청크: {self.chunk_count}개[/blue]")
                    
                    if self.chunk_count == 0:
                        self.console.print("[yellow]⚠️ 아직 결과가 없습니다. 마이크에 말해보세요![/yellow]")
                
                # 60초 후 자동 종료
                if timeout_count >= 60:
                    self.console.print("[yellow]⏰ 60초 타임아웃 - 테스트 종료[/yellow]")
                    break
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 테스트 오류: {e}[/red]")
            traceback.print_exc()
            return False
    
    def stop_test(self):
        """테스트 중단"""
        self.is_running = False
        
        if self.source:
            try:
                self.source.close()
            except Exception:
                pass
        
        self.console.print("\n" + "=" * 60)
        self.console.print("[bold blue]📊 테스트 완료[/bold blue]")
        self.console.print(f"📦 처리된 청크: {self.chunk_count}개")
        self.console.print("=" * 60)

def main():
    """메인 함수"""
    test = MicrophoneTestGist()
    
    try:
        console.clear()
        console.print("🎤 Gist 스타일 MicrophoneAudioSource 테스트", style="bold blue", justify="center")
        console.print("=" * 60, style="dim")
        console.print(f"⏰ 시작: {datetime.now().strftime('%H:%M:%S')}")
        console.print("💡 이번에는 Gist의 정확한 파이프라인을 사용합니다")
        console.print("=" * 60, style="dim")
        
        # 마이크 선택
        device_id = test.select_microphone()
        
        # 테스트 실행
        success = test.test_microphone_gist_style(device_id)
        
        if success:
            console.print("\n[bold green]🎉 테스트 성공![/bold green]")
        else:
            console.print("\n[red]❌ 테스트 실패[/red]")
            
    except KeyboardInterrupt:
        console.print("\n[yellow]👋 사용자 중단[/yellow]")
    except Exception as e:
        console.print(f"\n[red]❌ 오류: {e}[/red]")
        traceback.print_exc()
    finally:
        test.stop_test()

if __name__ == "__main__":
    main()