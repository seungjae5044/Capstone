#!/usr/bin/env python3
"""
MicrophoneAudioSource 테스트 파일
- MicrophoneAudioSource가 제대로 동작하는지 확인
- 오디오 입력을 받아서 간단한 정보를 출력
"""
import sys
import time
import signal
import threading
from datetime import datetime
import numpy as np
import sounddevice as sd
from rich.console import Console

# Diart 관련
from diart.sources import MicrophoneAudioSource
from pyannote.core import SlidingWindowFeature

console = Console()

class MicrophoneTest:
    def __init__(self):
        self.console = Console()
        self.is_running = False
        self.source = None
        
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
    
    def test_microphone_source(self, device_id):
        """MicrophoneAudioSource 테스트"""
        try:
            self.console.print("\n[blue]🎤 MicrophoneAudioSource 테스트 시작[/blue]")
            self.console.print("=" * 50)
            
            # MicrophoneAudioSource 생성
            self.console.print(f"[yellow]📡 MicrophoneAudioSource 생성 중... (장치: {device_id or '기본'})[/yellow]")
            self.source = MicrophoneAudioSource(16000, device=device_id)
            self.console.print("[green]✅ MicrophoneAudioSource 생성 완료[/green]")
            
            # 스트림 정보 및 속성 확인
            self.console.print(f"[dim]📊 스트림 정보:[/dim]")
            self.console.print(f"[dim]   - 샘플레이트: 16000Hz[/dim]")
            self.console.print(f"[dim]   - 장치 ID: {device_id or '기본'}[/dim]")
            
            # 소스 객체 속성 확인
            self.console.print(f"[dim]🔍 소스 객체 정보:[/dim]")
            self.console.print(f"[dim]   - 타입: {type(self.source)}[/dim]")
            self.console.print(f"[dim]   - 속성: {[attr for attr in dir(self.source) if not attr.startswith('_')][:10]}[/dim]")
            
            # 스트림 객체 확인
            if hasattr(self.source, 'stream'):
                self.console.print(f"[dim]   - 스트림 타입: {type(self.source.stream)}[/dim]")
                self.console.print(f"[dim]   - 스트림 속성: {[attr for attr in dir(self.source.stream) if not attr.startswith('_')][:10]}[/dim]")
            else:
                self.console.print(f"[red]   - ❌ 스트림 속성 없음![/red]")
            
            # 오디오 데이터 수집 변수
            self.chunk_count = 0
            self.total_samples = 0
            self.start_time = time.time()
            
            # 스트림 구독 (상세한 디버깅 포함)
            def on_audio_chunk(chunk):
                self.chunk_count += 1
                self.console.print(f"[cyan]🔊 데이터 수신! 청크 #{self.chunk_count} (타입: {type(chunk)})[/cyan]")
                
                if isinstance(chunk, SlidingWindowFeature):
                    # SlidingWindowFeature인 경우
                    audio_data = chunk.data
                    duration = chunk.sliding_window.duration
                    samples = audio_data.shape[1] if audio_data.ndim > 1 else len(audio_data)
                    
                    # RMS 계산
                    rms = np.sqrt(np.mean(audio_data ** 2))
                    max_val = np.max(np.abs(audio_data))
                    
                    self.total_samples += samples
                    elapsed = time.time() - self.start_time
                    
                    self.console.print(f"[green]📦 청크 #{self.chunk_count:3d}: "
                                     f"길이={duration:.2f}s, "
                                     f"샘플={samples:5d}, "
                                     f"RMS={rms:.4f}, "
                                     f"최대={max_val:.4f}, "
                                     f"경과={elapsed:.1f}s[/green]")
                    
                    # 5초마다 통계 출력
                    if self.chunk_count % 20 == 0:  # 대략 5초마다 (0.25초씩 20번)
                        avg_samples_per_sec = self.total_samples / elapsed if elapsed > 0 else 0
                        self.console.print(f"[blue]📈 통계: 총 {self.chunk_count}개 청크, "
                                         f"평균 {avg_samples_per_sec:.0f} 샘플/초[/blue]")
                
                elif hasattr(chunk, 'data'):
                    # numpy array나 다른 data 속성이 있는 경우
                    self.console.print(f"[yellow]🔍 데이터 속성 발견: shape={chunk.data.shape}, dtype={chunk.data.dtype}[/yellow]")
                    
                elif isinstance(chunk, np.ndarray):
                    # 직접 numpy array인 경우
                    self.console.print(f"[yellow]🔢 NumPy 배열: shape={chunk.shape}, dtype={chunk.dtype}[/yellow]")
                    rms = np.sqrt(np.mean(chunk ** 2))
                    max_val = np.max(np.abs(chunk))
                    self.console.print(f"[green]   RMS={rms:.4f}, 최대={max_val:.4f}[/green]")
                    
                else:
                    # 다른 형태의 데이터인 경우
                    self.console.print(f"[yellow]❓ 예상치 못한 데이터 형태: {type(chunk)}[/yellow]")
                    self.console.print(f"[yellow]   속성: {dir(chunk)[:10]}...[/yellow]")
            
            def on_error(error):
                self.console.print(f"[red]❌ 스트림 오류: {error}[/red]")
                import traceback
                self.console.print(f"[red]상세 오류: {traceback.format_exc()}[/red]")
                self.stop_test()
            
            def on_completed():
                self.console.print("[blue]✅ 스트림 완료[/blue]")
                self.stop_test()
            
            # 스트림 구독
            stream = self.source.stream.subscribe(
                on_next=on_audio_chunk,
                on_error=on_error,
                on_completed=on_completed
            )
            
            self.console.print("\n[green]🟢 테스트 시작 - 말해보세요![/green]")
            self.console.print("[dim]💡 종료: Ctrl+C[/dim]")
            self.console.print("-" * 50)
            
            self.is_running = True
            
            # 스트림 읽기 시작
            self.console.print("[yellow]🎯 source.read() 호출 중...[/yellow]")
            self.source.read()
            self.console.print("[green]✅ source.read() 완료[/green]")
            
            # 조금 대기한 후 상태 확인
            time.sleep(1)
            self.console.print(f"[cyan]⏰ 1초 대기 후 - 청크 수: {self.chunk_count}[/cyan]")
            
            # 테스트 실행
            timeout_count = 0
            while self.is_running:
                time.sleep(0.5)
                timeout_count += 1
                
                # 5초마다 상태 체크
                if timeout_count % 10 == 0:  # 0.5초 * 10 = 5초
                    elapsed = time.time() - self.start_time
                    self.console.print(f"[blue]⏳ {elapsed:.1f}초 경과 - 총 청크: {self.chunk_count}개[/blue]")
                    
                    if self.chunk_count == 0:
                        self.console.print("[yellow]⚠️ 아직 데이터를 받지 못했습니다. 마이크에 말해보세요![/yellow]")
                        
                # 30초 후 자동 종료 (테스트 목적)
                if timeout_count >= 60:  # 0.5초 * 60 = 30초
                    self.console.print("[yellow]⏰ 30초 타임아웃 - 테스트 종료[/yellow]")
                    break
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 테스트 오류: {e}[/red]")
            import traceback
            self.console.print(f"[red]상세 오류: {traceback.format_exc()}[/red]")
            return False
    
    def stop_test(self):
        """테스트 중단"""
        self.is_running = False
        
        if self.source:
            try:
                self.source.close()
            except Exception:
                pass
        
        # 최종 통계
        if hasattr(self, 'chunk_count') and hasattr(self, 'start_time'):
            elapsed = time.time() - self.start_time
            self.console.print("\n" + "=" * 50)
            self.console.print("[bold blue]📊 테스트 완료[/bold blue]")
            self.console.print(f"⏱️  총 시간: {elapsed:.1f}초")
            self.console.print(f"📦 총 청크: {self.chunk_count}개")
            if hasattr(self, 'total_samples'):
                self.console.print(f"🔢 총 샘플: {self.total_samples:,}개")
                if elapsed > 0:
                    rate = self.total_samples / elapsed
                    self.console.print(f"📈 평균 샘플레이트: {rate:.0f} 샘플/초")
            self.console.print("=" * 50)

def main():
    """메인 함수"""
    test = MicrophoneTest()
    
    try:
        console.clear()
        console.print("🎤 MicrophoneAudioSource 테스트", style="bold blue", justify="center")
        console.print("=" * 50, style="dim")
        console.print(f"⏰ 시작: {datetime.now().strftime('%H:%M:%S')}")
        console.print("💡 이 테스트는 MicrophoneAudioSource가 올바르게 오디오 데이터를 받는지 확인합니다")
        console.print("=" * 50, style="dim")
        
        # 마이크 선택
        device_id = test.select_microphone()
        
        # 테스트 실행
        success = test.test_microphone_source(device_id)
        
        if success:
            console.print("\n[bold green]🎉 테스트 성공![/bold green]")
        else:
            console.print("\n[red]❌ 테스트 실패[/red]")
            
    except KeyboardInterrupt:
        console.print("\n[yellow]👋 사용자 중단[/yellow]")
    except Exception as e:
        console.print(f"\n[red]❌ 오류: {e}[/red]")
    finally:
        test.stop_test()

if __name__ == "__main__":
    main()