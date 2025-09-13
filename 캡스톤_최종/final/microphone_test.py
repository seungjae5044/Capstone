#!/usr/bin/env python3
"""
마이크 테스트 도구
- 마이크 장치 목록 조회
- 마이크 테스트 및 볼륨 체크
- 실시간 볼륨 모니터링
"""
import sys
import time
import threading
import queue
import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

class MicrophoneTest:
    """마이크 테스트 클래스"""
    
    def __init__(self):
        self.console = Console()
        self.is_monitoring = False
        self.monitoring_thread = None
        
        # STT 관련
        self.whisper_model = None
        self.is_stt_active = False
        self.audio_queue = queue.Queue()
        self.stt_thread = None
        self.transcription_results = []
        
    def list_devices(self):
        """오디오 장치 목록 출력"""
        self.console.clear()
        self.console.print("🎤 오디오 장치 목록", style="bold blue", justify="center")
        self.console.print("=" * 60)
        
        try:
            devices = sd.query_devices()
            
            # 입력 장치
            input_devices = []
            output_devices = []
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    input_devices.append((i, device))
                if device['max_output_channels'] > 0:
                    output_devices.append((i, device))
            
            # 입력 장치 표시
            self.console.print("\n🎙️  입력 장치 (마이크):", style="bold green")
            if input_devices:
                table = Table(show_header=True, header_style="bold magenta")
                table.add_column("ID", style="dim", width=6)
                table.add_column("장치명", min_width=20)
                table.add_column("채널", justify="center", width=8)
                table.add_column("샘플레이트", justify="center", width=12)
                table.add_column("상태", justify="center", width=10)
                
                for device_id, device in input_devices:
                    status = "🟢 활성" if device['default_samplerate'] > 0 else "🔴 비활성"
                    table.add_row(
                        str(device_id),
                        device['name'][:40],
                        str(device['max_input_channels']),
                        f"{int(device['default_samplerate'])}Hz",
                        status
                    )
                
                self.console.print(table)
            else:
                self.console.print("[red]입력 장치를 찾을 수 없습니다[/red]")
            
            # 출력 장치 표시
            self.console.print("\n🔊 출력 장치 (스피커):", style="bold cyan")
            if output_devices:
                table = Table(show_header=True, header_style="bold magenta")
                table.add_column("ID", style="dim", width=6)
                table.add_column("장치명", min_width=20)
                table.add_column("채널", justify="center", width=8)
                table.add_column("샘플레이트", justify="center", width=12)
                table.add_column("상태", justify="center", width=10)
                
                for device_id, device in output_devices:
                    status = "🟢 활성" if device['default_samplerate'] > 0 else "🔴 비활성"
                    table.add_row(
                        str(device_id),
                        device['name'][:40],
                        str(device['max_output_channels']),
                        f"{int(device['default_samplerate'])}Hz",
                        status
                    )
                
                self.console.print(table)
            else:
                self.console.print("[red]출력 장치를 찾을 수 없습니다[/red]")
            
            # 기본 장치 정보
            try:
                default_input = sd.query_devices(kind='input')
                default_output = sd.query_devices(kind='output')
                
                self.console.print("\n⭐ 기본 장치:", style="bold yellow")
                self.console.print(f"   입력: {default_input['name']}")
                self.console.print(f"   출력: {default_output['name']}")
                
            except Exception as e:
                self.console.print(f"[red]기본 장치 정보 조회 실패: {e}[/red]")
            
        except Exception as e:
            self.console.print(f"[red]❌ 장치 목록 조회 실패: {e}[/red]")
    
    def test_microphone(self, device_id=None, duration=5):
        """마이크 테스트"""
        try:
            device_name = "기본 장치"
            if device_id is not None:
                device_info = sd.query_devices(device_id)
                device_name = device_info['name']
            
            self.console.print(f"\n🔊 마이크 테스트: {device_name}")
            self.console.print(f"⏱️  테스트 시간: {duration}초")
            self.console.print("💬 테스트 중에 말해보세요...")
            
            # 녹음 설정
            sample_rate = 16000
            
            # 녹음 시작
            recording = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype=np.float32,
                device=device_id
            )
            
            # 진행률 표시
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                console=self.console
            ) as progress:
                task = progress.add_task("녹음 중...", total=duration)
                
                for i in range(duration * 10):  # 0.1초마다 업데이트
                    time.sleep(0.1)
                    progress.update(task, advance=0.1)
            
            sd.wait()  # 녹음 완료 대기
            
            # 결과 분석
            self._analyze_recording(recording, sample_rate)
            
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 테스트 실패: {e}[/red]")
    
    def _analyze_recording(self, recording, sample_rate):
        """녹음 결과 분석"""
        # 통계 계산
        max_level = np.max(np.abs(recording))
        min_level = np.min(np.abs(recording))
        rms_level = np.sqrt(np.mean(recording ** 2))
        
        # 무음 구간 비율
        silence_threshold = 0.01
        silence_ratio = np.sum(np.abs(recording) < silence_threshold) / len(recording)
        
        # 클리핑 감지
        clipping_threshold = 0.95
        clipping_ratio = np.sum(np.abs(recording) > clipping_threshold) / len(recording)
        
        # 결과 표시
        self.console.print("\n📊 테스트 결과:")
        
        # 레벨 정보
        result_table = Table(show_header=True, header_style="bold blue")
        result_table.add_column("항목", style="cyan")
        result_table.add_column("값", style="white")
        result_table.add_column("상태", justify="center")
        
        # 최대 레벨
        if max_level < 0.01:
            max_status = "🔴 너무 낮음"
        elif max_level > 0.9:
            max_status = "🟡 너무 높음"
        else:
            max_status = "🟢 정상"
        result_table.add_row("최대 볼륨", f"{max_level:.3f}", max_status)
        
        # RMS 레벨
        if rms_level < 0.005:
            rms_status = "🔴 너무 낮음"
        elif rms_level > 0.3:
            rms_status = "🟡 너무 높음"
        else:
            rms_status = "🟢 정상"
        result_table.add_row("평균 볼륨", f"{rms_level:.3f}", rms_status)
        
        # 무음 비율
        if silence_ratio > 0.8:
            silence_status = "🔴 너무 많음"
        elif silence_ratio < 0.2:
            silence_status = "🟡 너무 적음"
        else:
            silence_status = "🟢 적절함"
        result_table.add_row("무음 비율", f"{silence_ratio*100:.1f}%", silence_status)
        
        # 클리핑 비율
        if clipping_ratio > 0.01:
            clipping_status = "🔴 클리핑 발생"
        else:
            clipping_status = "🟢 정상"
        result_table.add_row("클리핑 비율", f"{clipping_ratio*100:.3f}%", clipping_status)
        
        self.console.print(result_table)
        
        # 종합 평가
        if max_level < 0.01:
            self.console.print("\n[red]❌ 마이크가 작동하지 않거나 볼륨이 너무 낮습니다[/red]")
            self.console.print("   - 마이크 연결 상태를 확인하세요")
            self.console.print("   - 시스템 마이크 볼륨을 높이세요")
        elif clipping_ratio > 0.01:
            self.console.print("\n[yellow]⚠️ 입력 레벨이 너무 높아 음질이 손상될 수 있습니다[/yellow]")
            self.console.print("   - 시스템 마이크 볼륨을 낮추세요")
            self.console.print("   - 마이크와 거리를 조절하세요")
        elif rms_level < 0.005:
            self.console.print("\n[yellow]⚠️ 마이크 볼륨이 낮습니다[/yellow]")
            self.console.print("   - 마이크에 더 가까이서 말하세요")
            self.console.print("   - 시스템 마이크 볼륨을 높이세요")
        else:
            self.console.print("\n[green]✅ 마이크가 정상적으로 작동합니다![/green]")
    
    def monitor_realtime(self, device_id=None):
        """실시간 볼륨 모니터링"""
        try:
            device_name = "기본 장치"
            if device_id is not None:
                device_info = sd.query_devices(device_id)
                device_name = device_info['name']
            
            self.console.print(f"\n🎤 실시간 모니터링: {device_name}")
            self.console.print("💡 Ctrl+C를 눌러서 중지하세요")
            
            self.is_monitoring = True
            
            # 실시간 데이터 저장
            self.volume_data = []
            self.max_samples = 100  # 최근 100개 샘플만 유지
            
            # 모니터링 스레드 시작
            self.monitoring_thread = threading.Thread(
                target=self._monitoring_worker,
                args=(device_id,)
            )
            self.monitoring_thread.daemon = True
            self.monitoring_thread.start()
            
            # 실시간 표시
            self._display_realtime()
            
        except KeyboardInterrupt:
            self.console.print("\n[yellow]🛑 모니터링 중지[/yellow]")
        except Exception as e:
            self.console.print(f"[red]❌ 모니터링 실패: {e}[/red]")
        finally:
            self.is_monitoring = False
    
    def _monitoring_worker(self, device_id):
        """모니터링 작업 스레드"""
        try:
            sample_rate = 16000
            block_size = int(sample_rate * 0.1)  # 100ms 블록
            
            def audio_callback(indata, frames, time, status):
                if status:
                    print(f"Audio error: {status}")
                
                if self.is_monitoring:
                    # 볼륨 계산
                    volume = np.sqrt(np.mean(indata ** 2))
                    self.volume_data.append(volume)
                    
                    # 최대 샘플 수 유지
                    if len(self.volume_data) > self.max_samples:
                        self.volume_data.pop(0)
            
            # 스트림 시작
            with sd.InputStream(
                callback=audio_callback,
                channels=1,
                samplerate=sample_rate,
                blocksize=block_size,
                device=device_id
            ):
                while self.is_monitoring:
                    time.sleep(0.1)
                    
        except Exception as e:
            self.console.print(f"[red]모니터링 스레드 오류: {e}[/red]")
    
    def _display_realtime(self):
        """실시간 화면 표시"""
        try:
            with Live(self._create_monitor_panel(), refresh_per_second=10, console=self.console) as live:
                while self.is_monitoring:
                    live.update(self._create_monitor_panel())
                    time.sleep(0.1)
                    
        except KeyboardInterrupt:
            pass
    
    def _create_monitor_panel(self):
        """모니터링 패널 생성"""
        if not self.volume_data:
            current_volume = 0.0
            avg_volume = 0.0
            max_volume = 0.0
        else:
            current_volume = self.volume_data[-1]
            avg_volume = np.mean(self.volume_data)
            max_volume = np.max(self.volume_data)
        
        # 볼륨 바 생성
        bar_width = 40
        current_bar_length = int(current_volume * bar_width * 20)  # 스케일 조정
        current_bar = "█" * min(current_bar_length, bar_width)
        current_bar += "░" * (bar_width - len(current_bar))
        
        # 색상 결정
        if current_volume < 0.01:
            volume_color = "red"
            status = "🔴 무음"
        elif current_volume < 0.05:
            volume_color = "yellow"
            status = "🟡 낮음"
        elif current_volume < 0.3:
            volume_color = "green"
            status = "🟢 정상"
        else:
            volume_color = "red"
            status = "🔴 높음"
        
        # 패널 내용
        content = f"""
[bold]실시간 볼륨 레벨[/bold]

현재: [{volume_color}]{current_bar}[/{volume_color}] {current_volume:.3f}
평균: {avg_volume:.3f}
최대: {max_volume:.3f}

상태: {status}

[dim]샘플 수: {len(self.volume_data)}/{self.max_samples}[/dim]
        """.strip()
        
        return Panel(content, title="🎤 마이크 모니터링", border_style="blue")
    
    def load_whisper_model(self, model_size="small"):
        """Whisper 모델 로드"""
        try:
            if self.whisper_model is not None:
                return True
                
            self.console.print(f"[yellow]🤖 Whisper {model_size} 모델 로딩 중...[/yellow]")
            
            # 디바이스 설정
            if torch.cuda.is_available():
                device = "cuda"
                compute_type = "float16"
            else:
                device = "cpu"
                compute_type = "int8"
            
            self.whisper_model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                num_workers=1
            )
            
            self.console.print(f"[green]✅ Whisper 모델 로드 완료! ({device})[/green]")
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ Whisper 모델 로드 실패: {e}[/red]")
            return False
    
    def transcribe_audio(self, audio_data):
        """오디오 데이터를 텍스트로 변환"""
        if self.whisper_model is None:
            return ""
        
        try:
            # 오디오 전처리
            if len(audio_data) == 0 or np.max(np.abs(audio_data)) < 0.005:
                return ""
            
            audio_data = audio_data.astype(np.float32)
            
            # 정규화
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data = audio_data * 0.9 / max_val
            
            # Whisper 실행
            segments, info = self.whisper_model.transcribe(
                audio_data,
                language="ko",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                beam_size=1,
                temperature=0.1,
                word_timestamps=False
            )
            
            # 텍스트 추출
            texts = []
            for segment in segments:
                text = segment.text.strip()
                if len(text) > 0 and segment.end - segment.start > 0.2:
                    texts.append(text)
            
            return " ".join(texts).strip()
            
        except Exception as e:
            return f"[오류: {e}]"
    
    def realtime_stt(self, device_id=None, model_size="small"):
        """실시간 음성 인식"""
        try:
            # Whisper 모델 로드
            if not self.load_whisper_model(model_size):
                return
            
            device_name = "기본 장치"
            if device_id is not None:
                device_info = sd.query_devices(device_id)
                device_name = device_info['name']
            
            self.console.print(f"\n🎤 실시간 음성 인식: {device_name}")
            self.console.print(f"🤖 모델: Whisper {model_size}")
            self.console.print("💬 말하면 실시간으로 텍스트가 표시됩니다")
            self.console.print("💡 Ctrl+C를 눌러서 중지하세요")
            self.console.print("=" * 60)
            
            self.is_stt_active = True
            self.transcription_results = []
            
            # STT 처리 스레드 시작
            self.stt_thread = threading.Thread(
                target=self._stt_worker
            )
            self.stt_thread.daemon = True
            self.stt_thread.start()
            
            # 오디오 캡처 및 실시간 표시
            self._capture_and_display_stt(device_id)
            
        except KeyboardInterrupt:
            self.console.print("\n[yellow]🛑 음성 인식 중지[/yellow]")
        except Exception as e:
            self.console.print(f"[red]❌ 음성 인식 실패: {e}[/red]")
        finally:
            self.is_stt_active = False
            
            # 결과 저장 옵션
            if self.transcription_results:
                self._save_transcription_option()
    
    def _stt_worker(self):
        """STT 처리 작업 스레드"""
        audio_buffer = np.array([], dtype=np.float32)
        chunk_duration = 3.0  # 3초 청크
        sample_rate = 16000
        chunk_samples = int(sample_rate * chunk_duration)
        
        while self.is_stt_active:
            try:
                # 큐에서 오디오 데이터 가져오기
                if not self.audio_queue.empty():
                    chunk = self.audio_queue.get_nowait()
                    audio_buffer = np.concatenate([audio_buffer, chunk])
                    
                    # 충분한 길이가 모이면 처리
                    if len(audio_buffer) >= chunk_samples:
                        # 처리할 청크 추출
                        process_chunk = audio_buffer[:chunk_samples]
                        # 오버랩 유지 (1초)
                        overlap_samples = sample_rate
                        audio_buffer = audio_buffer[chunk_samples - overlap_samples:]
                        
                        # 음성 인식
                        text = self.transcribe_audio(process_chunk)
                        
                        if text:
                            timestamp = time.strftime("%H:%M:%S")
                            result = f"[{timestamp}] {text}"
                            self.transcription_results.append(result)
                            
                            # 실시간 출력
                            self.console.print(f"[cyan]{timestamp}[/cyan] {text}")
                
                time.sleep(0.1)
                
            except queue.Empty:
                time.sleep(0.1)
            except Exception as e:
                self.console.print(f"[red]STT 오류: {e}[/red]")
    
    def _capture_and_display_stt(self, device_id):
        """오디오 캡처 및 STT 표시"""
        try:
            sample_rate = 16000
            block_size = int(sample_rate * 0.5)  # 0.5초 블록
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    self.console.print(f"[red]오디오 상태: {status}[/red]")
                
                if self.is_stt_active:
                    # 모노 채널로 변환
                    audio_data = indata[:, 0] if indata.ndim > 1 else indata
                    self.audio_queue.put(audio_data.copy())
            
            # 스트림 시작
            with sd.InputStream(
                callback=audio_callback,
                channels=1,
                samplerate=sample_rate,
                blocksize=block_size,
                device=device_id,
                dtype=np.float32
            ):
                # 활성 상태 표시
                self.console.print("\n[green]🟢 음성 인식 활성화됨[/green]")
                self.console.print("[dim]말하세요...[/dim]\n")
                
                while self.is_stt_active:
                    time.sleep(0.1)
                    
        except Exception as e:
            self.console.print(f"[red]오디오 캡처 오류: {e}[/red]")
    
    def _save_transcription_option(self):
        """음성 인식 결과 저장 옵션"""
        try:
            self.console.print(f"\n📝 총 {len(self.transcription_results)}개의 음성 인식 결과가 있습니다")
            
            if self.console.input("결과를 파일로 저장하시겠습니까? (y/N): ").strip().lower() in ['y', 'yes', 'ㅇ']:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"stt_result_{timestamp}.txt"
                
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write("=" * 50 + "\n")
                    f.write("실시간 음성 인식 결과\n")
                    f.write(f"생성 시간: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("=" * 50 + "\n\n")
                    
                    for result in self.transcription_results:
                        f.write(result + "\n")
                    
                    f.write("\n" + "=" * 50 + "\n")
                    f.write("처리 완료\n")
                
                self.console.print(f"[green]✅ 저장됨: {filename}[/green]")
            
        except Exception as e:
            self.console.print(f"[red]저장 실패: {e}[/red]")

def main():
    """메인 함수"""
    test = MicrophoneTest()
    
    try:
        while True:
            test.console.clear()
            test.console.print("🎤 마이크 테스트 도구", style="bold blue", justify="center")
            test.console.print("=" * 50)
            
            test.console.print("\n📋 메뉴:")
            test.console.print("  1. 오디오 장치 목록 보기")
            test.console.print("  2. 마이크 테스트 (5초)")
            test.console.print("  3. 마이크 테스트 (사용자 정의)")
            test.console.print("  4. 실시간 볼륨 모니터링")
            test.console.print("  5. 실시간 음성 인식 (STT)")
            test.console.print("  6. 종료")
            
            choice = test.console.input("\n선택 (1-6): ").strip()
            
            if choice == "1":
                test.list_devices()
                test.console.input("\n계속하려면 Enter를 누르세요...")
                
            elif choice == "2":
                test.console.print("\n장치 ID를 입력하세요 (기본값: 시스템 기본):")
                device_input = test.console.input("장치 ID (Enter=기본): ").strip()
                
                try:
                    device_id = int(device_input) if device_input else None
                except ValueError:
                    device_id = None
                    test.console.print("[yellow]잘못된 입력, 기본 장치 사용[/yellow]")
                
                test.test_microphone(device_id, 5)
                test.console.input("\n계속하려면 Enter를 누르세요...")
                
            elif choice == "3":
                test.console.print("\n장치 ID를 입력하세요:")
                device_input = test.console.input("장치 ID (Enter=기본): ").strip()
                duration_input = test.console.input("테스트 시간(초) [기본값: 5]: ").strip()
                
                try:
                    device_id = int(device_input) if device_input else None
                except ValueError:
                    device_id = None
                
                try:
                    duration = int(duration_input) if duration_input else 5
                    duration = max(1, min(60, duration))  # 1-60초 제한
                except ValueError:
                    duration = 5
                
                test.test_microphone(device_id, duration)
                test.console.input("\n계속하려면 Enter를 누르세요...")
                
            elif choice == "4":
                test.console.print("\n장치 ID를 입력하세요:")
                device_input = test.console.input("장치 ID (Enter=기본): ").strip()
                
                try:
                    device_id = int(device_input) if device_input else None
                except ValueError:
                    device_id = None
                
                test.monitor_realtime(device_id)
                
            elif choice == "5":
                test.console.print("\n장치 ID를 입력하세요:")
                device_input = test.console.input("장치 ID (Enter=기본): ").strip()
                
                test.console.print("\nWhisper 모델 크기를 선택하세요:")
                test.console.print("  1. tiny (가장 빠름)")
                test.console.print("  2. base (빠름)")
                test.console.print("  3. small (균형) [추천]")
                test.console.print("  4. medium (정확)")
                test.console.print("  5. large (가장 정확)")
                
                model_choice = test.console.input("모델 선택 (1-5) [기본값: 3]: ").strip() or "3"
                model_map = {"1": "tiny", "2": "base", "3": "small", "4": "medium", "5": "large"}
                model_size = model_map.get(model_choice, "small")
                
                try:
                    device_id = int(device_input) if device_input else None
                except ValueError:
                    device_id = None
                
                test.realtime_stt(device_id, model_size)
                
            elif choice == "6":
                test.console.print("[green]👋 프로그램을 종료합니다[/green]")
                break
                
            else:
                test.console.print("[red]❌ 잘못된 선택입니다[/red]")
                time.sleep(1)
                
    except KeyboardInterrupt:
        test.console.print("\n[yellow]👋 프로그램을 종료합니다[/yellow]")
    except Exception as e:
        test.console.print(f"[red]❌ 오류: {e}[/red]")

if __name__ == "__main__":
    main()