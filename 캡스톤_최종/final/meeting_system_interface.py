#!/usr/bin/env python3
"""
🎯 Premium Meeting System Interface
- 통합 시스템 설정 및 관리
- 자동 Redis 서버 시작
- 회의 주제, 화자 수, 마이크 선택
- LLM 및 Diart 프로세스 자동 실행
- 아름다운 Rich UI
"""

import subprocess
import sys
import time
import threading
import signal
import os
from pathlib import Path
from typing import Optional, Dict, List
import json

# Rich UI components
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt, Confirm
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.live import Live
from rich.text import Text
from rich.align import Align
from rich.columns import Columns

# Local imports
from enhanced_microphone_utils import EnhancedMicrophoneManager, MicrophoneDevice
from redis_communication import RedisCommunicationManager

class MeetingSystemInterface:
    """Premium Meeting System Interface"""
    
    def __init__(self):
        self.console = Console()
        self.layout = Layout()
        self.live = None
        
        # System state
        self.redis_pid = None
        self.llm_pid = None
        self.diart_pid = None
        self.monitor_pid = None
        
        # Configuration
        self.config = {
            'meeting_topic': '',
            'speaker_count': None,
            'microphone': None,
            'redis_status': 'Not Started'
        }
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle termination signals"""
        self.console.print("\n[red]🛑 시스템 종료 중...[/red]")
        self.shutdown_all()
        sys.exit(0)
    
    def show_welcome_screen(self):
        """Show welcome screen"""
        self.console.clear()
        
        title = Text("🎯 Premium Meeting Evaluation System", style="bold blue", justify="center")
        subtitle = Text("통합 시스템 인터페이스", style="dim", justify="center")
        
        welcome_panel = Panel.fit(
            f"{title}\n{subtitle}\n\n"
            "🔥 새로운 통합 인터페이스\n"
            "🎨 한 곳에서 모든 설정 관리\n"
            "🚀 자동 프로세스 실행\n"
            "📊 실시간 시스템 모니터링",
            border_style="blue",
            title="환영합니다!"
        )
        
        self.console.print(welcome_panel)
        self.console.print()
    
    def start_redis_server(self) -> bool:
        """Start Redis server automatically"""
        self.console.print("[yellow]🔴 Redis 서버 시작 중...[/yellow]")
        
        try:
            # Check if Redis is already running
            result = subprocess.run(['redis-cli', 'ping'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                self.console.print("[green]✅ Redis 서버가 이미 실행 중입니다.[/green]")
                self.config['redis_status'] = 'Running'
                return True
        except:
            pass
        
        try:
            # Start Redis server
            redis_process = subprocess.Popen(
                ['redis-server', '--daemonize', 'yes'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            # Wait a moment and check
            time.sleep(2)
            result = subprocess.run(['redis-cli', 'ping'], 
                                  capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                self.console.print("[green]✅ Redis 서버 시작 성공![/green]")
                self.config['redis_status'] = 'Running'
                return True
            else:
                self.console.print("[red]❌ Redis 서버 시작 실패[/red]")
                return False
                
        except Exception as e:
            self.console.print(f"[red]❌ Redis 서버 시작 오류: {e}[/red]")
            return False
    
    def collect_meeting_topic(self):
        """Collect meeting topic from user"""
        self.console.print("\n[bold cyan]📝 회의 설정[/bold cyan]")
        
        topic = Prompt.ask(
            "회의 주제를 입력하세요",
            default="새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안"
        )
        
        self.config['meeting_topic'] = topic
        self.console.print(f"[green]✅ 회의 주제: {topic}[/green]")
    
    def collect_speaker_count(self):
        """Collect speaker count from user"""
        self.console.print("\n[bold cyan]👥 화자 설정[/bold cyan]")
        
        use_auto = Confirm.ask("화자 수 자동 감지를 사용하시겠습니까?", default=True)
        
        if use_auto:
            self.config['speaker_count'] = None
            self.console.print("[green]✅ 화자 수: 자동 감지[/green]")
        else:
            count = IntPrompt.ask("화자 수를 입력하세요 (2-6)", default=3)
            count = max(2, min(6, count))  # 2-6 범위로 제한
            self.config['speaker_count'] = count
            self.console.print(f"[green]✅ 화자 수: {count}명[/green]")
    
    def collect_microphone_selection(self):
        """Collect microphone selection from user"""
        self.console.print("\n[bold cyan]🎤 마이크 설정[/bold cyan]")
        
        # Initialize microphone manager
        mic_manager = EnhancedMicrophoneManager()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task("마이크 스캔 중...", total=None)
            microphones = mic_manager.scan_microphones()
            progress.update(task, completed=1)
        
        if not microphones:
            self.console.print("[red]❌ 사용 가능한 마이크를 찾을 수 없습니다.[/red]")
            return False
        
        # Display microphones
        mic_manager.display_microphones(microphones)
        
        # Auto-select or manual selection
        use_auto = Confirm.ask("첫 번째 마이크를 자동 선택하시겠습니까?", default=True)
        
        if use_auto:
            selected_mic = microphones[0]
            self.console.print(f"[green]✅ 자동 선택: {selected_mic.name}[/green]")
        else:
            # Manual selection
            mic_ids = [mic.id for mic in microphones]
            
            while True:
                try:
                    choice = IntPrompt.ask(f"마이크 ID 선택 ({min(mic_ids)}-{max(mic_ids)})")
                    selected_mic = next((mic for mic in microphones if mic.id == choice), None)
                    if selected_mic:
                        break
                    else:
                        self.console.print("[red]❌ 잘못된 ID입니다.[/red]")
                except:
                    self.console.print("[red]❌ 숫자를 입력하세요.[/red]")
        
        # Test microphone
        test_mic = Confirm.ask(f"선택한 마이크를 테스트하시겠습니까?", default=True)
        
        if test_mic:
            self.console.print("[yellow]🎤 마이크 테스트 중...[/yellow]")
            success = mic_manager.test_microphone_detailed(selected_mic, duration=2.0)
            
            if not success:
                retry = Confirm.ask("마이크 테스트 실패. 계속 진행하시겠습니까?", default=False)
                if not retry:
                    return False
        
        self.config['microphone'] = {
            'id': selected_mic.id,
            'name': selected_mic.name,
            'channels': selected_mic.channels,
            'samplerate': selected_mic.samplerate
        }
        
        self.console.print(f"[green]✅ 마이크 설정 완료: {selected_mic.name}[/green]")
        return True
    
    def show_configuration_summary(self):
        """Show configuration summary"""
        self.console.print("\n[bold cyan]📋 설정 요약[/bold cyan]")
        
        summary_table = Table(show_header=False, box=None)
        summary_table.add_column("항목", style="cyan", width=15)
        summary_table.add_column("값", style="white")
        
        summary_table.add_row("회의 주제", self.config['meeting_topic'])
        summary_table.add_row("화자 수", str(self.config['speaker_count']) if self.config['speaker_count'] else "자동 감지")
        summary_table.add_row("마이크", self.config['microphone']['name'] if self.config['microphone'] else "없음")
        summary_table.add_row("Redis", self.config['redis_status'])
        
        summary_panel = Panel(summary_table, title="시스템 설정", border_style="green")
        self.console.print(summary_panel)
        
        return Confirm.ask("\n이 설정으로 시스템을 시작하시겠습니까?", default=True)
    
    def launch_llm_process(self):
        """Launch LLM process with topic"""
        self.console.print("[yellow]🧠 LLM 프로세서 시작 중...[/yellow]")
        
        try:
            # Prepare command with environment variables
            cmd = [
                'bash', '-c',
                f'export KMP_DUPLICATE_LIB_OK=TRUE && '
                f'export OMP_NUM_THREADS=1 && '
                f'source ~/anaconda3/etc/profile.d/conda.sh && '
                f'conda activate llm && '
                f'cd "{Path(__file__).parent}" && '
                f'python llm_processor.py --topic "{self.config["meeting_topic"]}" </dev/null'
            ]
            
            # Create log file for LLM
            log_file = Path(__file__).parent / "llm_processor.log"
            
            # Start LLM process with proper pipe handling
            with open(log_file, 'w') as f:
                self.llm_pid = subprocess.Popen(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    preexec_fn=os.setsid if hasattr(os, 'setsid') else None
                )
            
            self.console.print("[green]✅ LLM 프로세서 시작됨[/green]")
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ LLM 프로세서 시작 실패: {e}[/red]")
            return False
    
    def launch_diart_process(self):
        """Launch Diart process with speaker count and microphone"""
        self.console.print("[yellow]🎤 Diart 프로세서 시작 중...[/yellow]")
        
        try:
            # Prepare command arguments with environment variables
            cmd_parts = [
                'export KMP_DUPLICATE_LIB_OK=TRUE',
                'export OMP_NUM_THREADS=1',
                'source ~/anaconda3/etc/profile.d/conda.sh',
                'conda activate diart',
                f'cd "{Path(__file__).parent}"',
                'python diart_processor.py --source microphone'
            ]
            
            # Add microphone device if specified
            if self.config['microphone']:
                cmd_parts[-1] += f" --device {self.config['microphone']['id']}"
            
            # Add speaker count if specified
            if self.config['speaker_count']:
                cmd_parts[-1] += f" --speakers {self.config['speaker_count']}"
            
            # Add meeting topic
            cmd_parts[-1] += f" --topic \"{self.config['meeting_topic']}\""
            
            cmd = ['bash', '-c', ' && '.join(cmd_parts)]
            
            self.console.print(f"[dim]실행 명령: {cmd_parts[-1]}[/dim]")
            
            # Create log file for Diart
            log_file = Path(__file__).parent / "diart_processor.log"
            
            # Start Diart process with proper pipe handling
            with open(log_file, 'w') as f:
                self.diart_pid = subprocess.Popen(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    preexec_fn=os.setsid if hasattr(os, 'setsid') else None
                )
            
            self.console.print("[green]✅ Diart 프로세서 시작됨[/green]")
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ Diart 프로세서 시작 실패: {e}[/red]")
            return False
    
    def launch_monitor_process(self):
        """Launch monitor process"""
        self.console.print("[yellow]📊 실시간 모니터 시작 중...[/yellow]")
        
        try:
            cmd = [
                'bash', '-c',
                f'source ~/anaconda3/etc/profile.d/conda.sh && '
                f'conda activate llm && '
                f'cd "{Path(__file__).parent}" && '
                f'python realtime_monitor.py'
            ]
            
            # Start monitor process
            self.monitor_pid = subprocess.Popen(
                cmd,
                preexec_fn=os.setsid if hasattr(os, 'setsid') else None
            )
            
            self.console.print("[green]✅ 실시간 모니터 시작됨[/green]")
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 모니터 시작 실패: {e}[/red]")
            return False
    
    def show_system_status(self):
        """Show system status"""
        status_table = Table(title="🚀 시스템 상태", show_header=True, header_style="bold magenta")
        status_table.add_column("프로세스", style="cyan", width=15)
        status_table.add_column("상태", width=15)
        status_table.add_column("PID", width=10)
        
        processes = [
            ("Redis 서버", "🟢 실행 중" if self.config['redis_status'] == 'Running' else "🔴 중지", "-"),
            ("LLM 프로세서", "🟢 실행 중" if self.llm_pid else "🔴 중지", str(self.llm_pid.pid) if self.llm_pid else "-"),
            ("Diart 프로세서", "🟢 실행 중" if self.diart_pid else "🔴 중지", str(self.diart_pid.pid) if self.diart_pid else "-"),
            ("실시간 모니터", "🟢 실행 중" if self.monitor_pid else "🔴 중지", str(self.monitor_pid.pid) if self.monitor_pid else "-")
        ]
        
        for name, status, pid in processes:
            status_table.add_row(name, status, pid)
        
        self.console.print(status_table)
    
    def wait_for_completion(self):
        """Wait for user to stop the system"""
        self.console.print("\n[bold green]✅ 모든 프로세스가 시작되었습니다![/bold green]")
        self.console.print("[yellow]💡 시스템이 실행 중입니다. Ctrl+C로 종료할 수 있습니다.[/yellow]")
        
        try:
            while True:
                # Check if processes are still running
                if self.llm_pid and self.llm_pid.poll() is not None:
                    self.console.print("[red]⚠️ LLM 프로세서가 종료되었습니다.[/red]")
                    break
                
                if self.diart_pid and self.diart_pid.poll() is not None:
                    self.console.print("[red]⚠️ Diart 프로세서가 종료되었습니다.[/red]")
                    break
                
                time.sleep(1)
                
        except KeyboardInterrupt:
            self.console.print("\n[yellow]🛑 사용자가 시스템을 종료했습니다.[/yellow]")
    
    def shutdown_all(self):
        """Shutdown all processes"""
        self.console.print("[yellow]🛑 모든 프로세스 종료 중...[/yellow]")
        
        # Terminate processes
        for process_name, process in [
            ("모니터", self.monitor_pid),
            ("Diart", self.diart_pid), 
            ("LLM", self.llm_pid)
        ]:
            if process:
                try:
                    # Try to terminate process group if possible
                    if hasattr(os, 'killpg'):
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                        except:
                            process.terminate()
                    else:
                        process.terminate()
                    
                    # Wait with timeout
                    try:
                        process.wait(timeout=3)
                        self.console.print(f"[green]✅ {process_name} 프로세스 종료[/green]")
                    except subprocess.TimeoutExpired:
                        # Force kill if needed
                        if hasattr(os, 'killpg'):
                            try:
                                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                            except:
                                process.kill()
                        else:
                            process.kill()
                        self.console.print(f"[yellow]⚠️ {process_name} 프로세스 강제 종료[/yellow]")
                        
                except Exception as e:
                    self.console.print(f"[red]❌ {process_name} 프로세스 종료 실패: {e}[/red]")
        
        self.console.print("[green]✅ 시스템 종료 완료[/green]")
    
    def run(self):
        """Main run method"""
        try:
            # Welcome screen
            self.show_welcome_screen()
            
            # Step 1: Start Redis
            if not self.start_redis_server():
                self.console.print("[red]❌ Redis 서버 시작 실패. 종료합니다.[/red]")
                return False
            
            # Step 2: Collect configuration
            self.collect_meeting_topic()
            self.collect_speaker_count()
            
            if not self.collect_microphone_selection():
                self.console.print("[red]❌ 마이크 설정 실패. 종료합니다.[/red]")
                return False
            
            # Step 3: Show summary and confirm
            if not self.show_configuration_summary():
                self.console.print("[yellow]⏹️ 사용자가 시작을 취소했습니다.[/yellow]")
                return False
            
            # Step 4: Launch processes
            self.console.print("\n[bold cyan]🚀 시스템 시작 중...[/bold cyan]")
            
            if not self.launch_llm_process():
                return False
            
            time.sleep(2)  # Give LLM time to start
            
            if not self.launch_diart_process():
                return False
            
            time.sleep(3)  # Give Diart time to start
            
            if not self.launch_monitor_process():
                return False
            
            # Step 5: Show status and wait
            self.show_system_status()
            self.wait_for_completion()
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 시스템 오류: {e}[/red]")
            return False
        finally:
            self.shutdown_all()

def main():
    """Main function"""
    interface = MeetingSystemInterface()
    success = interface.run()
    
    if success:
        print("✅ 시스템이 정상적으로 종료되었습니다.")
    else:
        print("❌ 시스템 실행 중 오류가 발생했습니다.")

if __name__ == "__main__":
    main()