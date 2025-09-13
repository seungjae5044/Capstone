#!/usr/bin/env python3
"""
🔬 Premium Meeting System Tester
- Premium Diart 프로세서 테스트
- Enhanced 마이크 유틸리티 테스트  
- Redis 통신 테스트
- 전체 시스템 통합 테스트
"""

import sys
import time
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.columns import Columns

# Local imports
try:
    from enhanced_microphone_utils import EnhancedMicrophoneManager
    from redis_communication import RedisCommunicationManager, MessageType
except ImportError as e:
    print(f"❌ Import 오류: {e}")
    print("💡 final 폴더에서 스크립트를 실행하세요.")
    sys.exit(1)

class PremiumSystemTester:
    """Premium system comprehensive tester"""
    
    def __init__(self):
        self.console = Console()
        self.test_results = {}
        
    def show_header(self):
        """Show test header"""
        self.console.clear()
        title = Panel.fit(
            "🔬 Premium Meeting System Tester\n"
            "전체 시스템 진단 및 테스트",
            border_style="bold blue"
        )
        self.console.print(title)
        self.console.print()
    
    def test_dependencies(self) -> bool:
        """Test all required dependencies"""
        self.console.print("[bold cyan]1️⃣ 의존성 라이브러리 테스트[/bold cyan]")
        
        dependencies = {
            "torch": "PyTorch (ML 기반)",
            "diart": "Diart (화자 분리)",
            "faster_whisper": "Faster Whisper (STT)",
            "sounddevice": "SoundDevice (오디오)",
            "redis": "Redis (통신)",
            "rich": "Rich (UI)",
            "numpy": "NumPy (수치 계산)"
        }
        
        results_table = Table(show_header=True, header_style="bold magenta")
        results_table.add_column("라이브러리", style="cyan", width=20)
        results_table.add_column("설명", style="white", width=25)
        results_table.add_column("상태", width=15)
        results_table.add_column("버전", width=15)
        
        all_ok = True
        
        for lib, desc in dependencies.items():
            try:
                module = __import__(lib)
                version = getattr(module, '__version__', 'Unknown')
                status = "[green]✅ 설치됨[/green]"
                results_table.add_row(lib, desc, status, version)
            except ImportError:
                status = "[red]❌ 없음[/red]"
                results_table.add_row(lib, desc, status, "N/A")
                all_ok = False
        
        self.console.print(results_table)
        self.test_results['dependencies'] = all_ok
        self.console.print()
        
        return all_ok
    
    def test_microphones(self) -> bool:
        """Test microphone functionality"""
        self.console.print("[bold cyan]2️⃣ 마이크 시스템 테스트[/bold cyan]")
        
        try:
            mic_manager = EnhancedMicrophoneManager()
            
            # Scan microphones
            microphones = mic_manager.scan_microphones()
            
            if not microphones:
                self.console.print("[red]❌ 사용 가능한 마이크를 찾을 수 없습니다.[/red]")
                self.test_results['microphones'] = False
                return False
            
            # Display found microphones
            mic_manager.display_microphones(microphones)
            
            # Test first microphone
            self.console.print(f"\n[yellow]🔍 첫 번째 마이크 테스트: {microphones[0].name}[/yellow]")
            
            success = mic_manager.test_microphone_detailed(microphones[0], duration=2.0)
            
            self.test_results['microphones'] = success
            self.console.print()
            
            return success
            
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 테스트 실패: {e}[/red]")
            self.test_results['microphones'] = False
            return False
    
    def test_redis(self) -> bool:
        """Test Redis connectivity"""
        self.console.print("[bold cyan]3️⃣ Redis 통신 테스트[/bold cyan]")
        
        try:
            redis_manager = RedisCommunicationManager()
            
            # Test connection
            if not redis_manager.ping():
                self.console.print("[red]❌ Redis 서버에 연결할 수 없습니다.[/red]")
                self.console.print("[yellow]💡 Redis 서버를 시작하려면: ./start_redis.sh[/yellow]")
                self.test_results['redis'] = False
                return False
            
            self.console.print("[green]✅ Redis 서버 연결 성공[/green]")
            
            # Test message sending/receiving
            test_data = {
                'test': True,
                'timestamp': time.time(),
                'message': 'Premium System Test'
            }
            
            # Send test message
            redis_manager.send_message(
                queue="test",
                msg_type=MessageType.STATUS,
                data=test_data,
                sender="system_tester"
            )
            
            self.console.print("[green]✅ 메시지 전송 성공[/green]")
            
            # Receive test message
            message = redis_manager.receive_message("test", timeout=2)
            
            if message and message.data.get('test'):
                self.console.print("[green]✅ 메시지 수신 성공[/green]")
                success = True
            else:
                self.console.print("[yellow]⚠️ 메시지 수신 실패 (타임아웃)[/yellow]")
                success = False
            
            # Cleanup
            redis_manager.clear_queue("test")
            redis_manager.close()
            
            self.test_results['redis'] = success
            self.console.print()
            
            return success
            
        except Exception as e:
            self.console.print(f"[red]❌ Redis 테스트 실패: {e}[/red]")
            self.test_results['redis'] = False
            return False
    
    def test_diart_imports(self) -> bool:
        """Test Diart-related imports"""
        self.console.print("[bold cyan]4️⃣ Diart 모듈 테스트[/bold cyan]")
        
        diart_modules = {
            "diart": "Diart 메인",
            "diart.operators": "Diart 오퍼레이터",
            "diart.sources": "Diart 소스",
            "pyannote.core": "Pyannote 코어",
            "pyannote.audio": "Pyannote 오디오"
        }
        
        results_table = Table(show_header=True, header_style="bold magenta")
        results_table.add_column("모듈", style="cyan", width=25)
        results_table.add_column("설명", style="white", width=20)
        results_table.add_column("상태", width=15)
        
        all_ok = True
        
        for module, desc in diart_modules.items():
            try:
                __import__(module)
                status = "[green]✅ 정상[/green]"
                results_table.add_row(module, desc, status)
            except ImportError as e:
                status = f"[red]❌ 실패[/red]"
                results_table.add_row(module, desc, status)
                all_ok = False
        
        self.console.print(results_table)
        self.test_results['diart_imports'] = all_ok
        self.console.print()
        
        return all_ok
    
    def test_file_structure(self) -> bool:
        """Test file structure"""
        self.console.print("[bold cyan]5️⃣ 파일 구조 테스트[/bold cyan]")
        
        required_files = {
            "diart_processor.py": "Premium Diart 프로세서",
            "enhanced_microphone_utils.py": "향상된 마이크 유틸리티",
            "redis_communication.py": "Redis 통신 모듈",
            "meeting_evaluator.py": "회의 평가기",
            "llm_processor.py": "LLM 프로세서",
            "realtime_monitor.py": "실시간 모니터",
            "launch_diart.sh": "Diart 런처",
            "launch_llm.sh": "LLM 런처",
            "launch_monitor.sh": "모니터 런처",
            "start_meeting_system.sh": "시스템 런처",
            "start_redis.sh": "Redis 런처"
        }
        
        results_table = Table(show_header=True, header_style="bold magenta")
        results_table.add_column("파일", style="cyan", width=30)
        results_table.add_column("설명", style="white", width=25)
        results_table.add_column("상태", width=15)
        
        all_ok = True
        
        for filename, desc in required_files.items():
            filepath = Path(filename)
            if filepath.exists():
                status = "[green]✅ 존재[/green]"
                results_table.add_row(filename, desc, status)
            else:
                status = "[red]❌ 없음[/red]"
                results_table.add_row(filename, desc, status)
                all_ok = False
        
        self.console.print(results_table)
        self.test_results['file_structure'] = all_ok
        self.console.print()
        
        return all_ok
    
    def show_summary(self):
        """Show test summary"""
        self.console.print("[bold cyan]📊 테스트 결과 요약[/bold cyan]")
        
        summary_table = Table(show_header=True, header_style="bold magenta")
        summary_table.add_column("테스트 항목", style="cyan", width=20)
        summary_table.add_column("결과", width=15)
        summary_table.add_column("권장사항", style="yellow", width=40)
        
        recommendations = {
            'dependencies': "pip install -r requirements.txt 실행",
            'microphones': "마이크 권한 확인 또는 다른 마이크 사용",
            'redis': "./start_redis.sh 실행하여 Redis 서버 시작",
            'diart_imports': "diart 환경에서 pip install diart pyannote.audio",
            'file_structure': "누락된 파일을 final 폴더에 복사"
        }
        
        for test_name, result in self.test_results.items():
            status = "[green]✅ 통과[/green]" if result else "[red]❌ 실패[/red]"
            recommendation = "" if result else recommendations.get(test_name, "문제 해결 필요")
            
            display_name = {
                'dependencies': '의존성 라이브러리',
                'microphones': '마이크 시스템',
                'redis': 'Redis 통신',
                'diart_imports': 'Diart 모듈',
                'file_structure': '파일 구조'
            }.get(test_name, test_name)
            
            summary_table.add_row(display_name, status, recommendation)
        
        self.console.print(summary_table)
        
        # Overall status
        all_passed = all(self.test_results.values())
        if all_passed:
            overall_panel = Panel(
                "[green]🎉 모든 테스트 통과!\n"
                "Premium Meeting System이 정상적으로 작동할 준비가 되었습니다.\n\n"
                "시스템 시작: ./start_meeting_system.sh[/green]",
                title="✅ 시스템 준비 완료",
                border_style="green"
            )
        else:
            failed_count = sum(1 for result in self.test_results.values() if not result)
            overall_panel = Panel(
                f"[red]❌ {failed_count}개 테스트 실패\n"
                "위의 권장사항을 따라 문제를 해결한 후 다시 테스트하세요.\n\n"
                "재테스트: python test_premium_system.py[/red]",
                title="⚠️ 시스템 설정 필요",
                border_style="red"
            )
        
        self.console.print()
        self.console.print(overall_panel)
    
    def run_all_tests(self):
        """Run all system tests"""
        self.show_header()
        
        tests = [
            ("의존성 확인", self.test_dependencies),
            ("마이크 테스트", self.test_microphones),
            ("Redis 테스트", self.test_redis),
            ("Diart 모듈", self.test_diart_imports),
            ("파일 구조", self.test_file_structure)
        ]
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            
            for test_name, test_func in tests:
                task = progress.add_task(f"실행 중: {test_name}", total=1)
                
                try:
                    test_func()
                    progress.update(task, completed=1)
                except Exception as e:
                    self.console.print(f"[red]❌ {test_name} 테스트 오류: {e}[/red]")
                    self.test_results[test_name] = False
                    progress.update(task, completed=1)
        
        self.show_summary()

def main():
    """Main function"""
    tester = PremiumSystemTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()