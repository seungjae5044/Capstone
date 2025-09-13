"""
터미널 인터페이스 모듈
"""
import sys
import signal
from pathlib import Path
from typing import Optional
import argparse
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.panel import Panel
from rich.markdown import Markdown


from ..config.settings import STORAGE_SETTINGS

class TerminalUI:
    """터미널 인터페이스 클래스"""
    
    def __init__(self):
        from ..app import MeetingApp
        """터미널 UI 초기화"""
        self.console = Console()
        self.app: Optional[MeetingApp] = None
        
        # 시그널 핸들러 설정
        signal.signal(signal.SIGINT, self._handle_sigint)
        signal.signal(signal.SIGTERM, self._handle_sigterm)
    
    def _handle_sigint(self, signum, frame):
        """SIGINT (Ctrl+C) 핸들러"""
        self.console.print("\n[yellow]⚠️ Ctrl+C가 감지되었습니다.[/yellow]")
        if self.app and self.app.state.is_active:
            if Confirm.ask("회의를 종료하시겠습니까?"):
                self.app.stop()
        sys.exit(0)
    
    def _handle_sigterm(self, signum, frame):
        """SIGTERM 핸들러"""
        self.console.print("\n[yellow]⚠️ 종료 신호가 감지되었습니다.[/yellow]")
        if self.app and self.app.state.is_active:
            self.app.stop()
        sys.exit(0)

    # app.py에서 필요한 비동기 메서드들
    async def get_command(self) -> str:
        """명령어 입력받기"""
        try:
            command = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: Prompt.ask("\n명령어를 입력하세요", choices=[
                    "start_realtime", "stop_realtime", "process_file",
                    "summary", "stats", "exit"
                ])
            )
            return command
        except KeyboardInterrupt:
            return "exit"

    async def show_error(self, error_msg: str) -> None:
        """오류 메시지 표시"""
        self.console.print(f"\n[red]❌ 오류: {error_msg}[/red]")

    async def get_topic(self) -> str:
        """회의 주제 입력받기"""
        topic = await asyncio.get_event_loop().run_in_executor(
            None, lambda: Prompt.ask("회의 주제를 입력하세요")
        )
        return topic

    async def get_num_participants(self) -> int:
        """참가자 수 입력받기"""
        while True:
            try:
                num_str = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: Prompt.ask("참가자 수를 입력하세요")
                )
                num = int(num_str)
                if num > 0:
                    return num
                self.console.print("[red]참가자 수는 1명 이상이어야 합니다.[/red]")
            except ValueError:
                self.console.print("[red]올바른 숫자를 입력해주세요.[/red]")

    async def get_audio_file(self) -> Optional[str]:
        """오디오 파일 경로 입력받기"""
        file_path = await asyncio.get_event_loop().run_in_executor(
            None, lambda: Prompt.ask("오디오 파일 경로를 입력하세요 (취소: 빈 칸)")
        )
        return file_path.strip() if file_path.strip() else None

    async def show_message(self, message: str) -> None:
        """일반 메시지 표시"""
        self.console.print(f"\n[blue]{message}[/blue]")

    async def update_realtime_display(self, evaluation) -> None:
        """실시간 평가 결과 표시"""
        self.console.print(f"\n[green]평가 완료: {evaluation.text[:50]}...[/green]")

    async def show_stats(self, stats) -> None:
        """통계 정보 표시"""
        self.console.print("\n[bold cyan]📊 회의 통계[/bold cyan]")
        self.console.print("통계 표시 기능 준비 중...")

    async def show_summary(self, summary) -> None:
        """요약 결과 표시"""
        self.console.print("\n[bold cyan]📝 회의 요약[/bold cyan]")
        if hasattr(summary, 'summary'):
            self.console.print(f"\n요약: {summary.summary}")

    def _print_welcome(self):
        """환영 메시지 출력"""
        welcome_text = """
# 실시간 회의 평가 시스템

이 프로그램은 실시간으로 회의를 분석하고 평가합니다.

## 주요 기능
- 실시간 음성-텍스트 변환 (Whisper)
- 실시간 화자 분리 (Diart)
- LLM 기반 회의 평가
  - 주제 일치성 평가
  - 신규성 평가
  - 발화자별 기여도 분석
- 실시간 시각화
- 회의 요약 및 보고서 생성

## 사용 방법
1. 회의 주제와 참가자 수를 입력합니다.
2. 회의가 시작되면 자동으로 음성을 분석합니다.
3. Ctrl+C를 눌러 회의를 종료할 수 있습니다.
4. 종료 시 자동으로 요약이 생성되고 저장됩니다.
"""
        self.console.print(Panel(Markdown(welcome_text), title="Welcome"))
    
    def _get_meeting_info(self) -> tuple[str, int]:
        """
        회의 정보 입력 받기
        
        Returns:
            (주제, 참가자 수) 튜플
        """
        self.console.print("\n[bold cyan]회의 정보 입력[/bold cyan]")
        
        # 주제 입력
        while True:
            topic = Prompt.ask("회의 주제")
            if topic.strip():
                break
            self.console.print("[red]❌ 주제를 입력해주세요.[/red]")
        
        # 참가자 수 입력
        while True:
            try:
                num_participants = int(Prompt.ask("참가자 수"))
                if num_participants > 0:
                    break
                self.console.print("[red]❌ 참가자 수는 1명 이상이어야 합니다.[/red]")
            except ValueError:
                self.console.print("[red]❌ 올바른 숫자를 입력해주세요.[/red]")
        
        return topic, num_participants
    
    def _get_output_dir(self) -> Optional[Path]:
        """
        출력 디렉토리 설정
        
        Returns:
            출력 디렉토리 경로 (None: 기본값 사용)
        """
        if not Confirm.ask("기본 출력 디렉토리를 사용하시겠습니까?"):
            while True:
                path = Prompt.ask("출력 디렉토리 경로")
                output_dir = Path(path)
                if output_dir.exists() and output_dir.is_dir():
                    return output_dir
                if Confirm.ask("디렉토리가 존재하지 않습니다. 생성하시겠습니까?"):
                    output_dir.mkdir(parents=True, exist_ok=True)
                    return output_dir
                self.console.print("[red]❌ 올바른 디렉토리 경로를 입력해주세요.[/red]")
        
        return None
    
    def run(self):
        """터미널 UI 실행"""
        try:
            # 환영 메시지
            self._print_welcome()
            
            # 회의 정보 입력
            topic, num_participants = self._get_meeting_info()
            
            # 출력 디렉토리 설정
            output_dir = self._get_output_dir()
            
            # 회의 시작
            self.console.print("\n[bold green]회의를 시작합니다...[/bold green]")
            self.app = MeetingApp(
                topic=topic,
                num_participants=num_participants,
                output_dir=output_dir,
            )
            
            # 컨텍스트 매니저로 회의 실행
            with self.app:
                self.console.print("\n[yellow]회의가 진행 중입니다. Ctrl+C를 눌러 종료할 수 있습니다.[/yellow]")
                # 메인 스레드는 상태 모니터링에 사용됨
                while self.app.state.is_active:
                    pass
            
        except KeyboardInterrupt:
            self.console.print("\n[yellow]⚠️ 프로그램이 중단되었습니다.[/yellow]")
        except Exception as e:
            self.console.print(f"\n[red]❌ 오류가 발생했습니다: {e}[/red]")
        finally:
            if self.app and self.app.state.is_active:
                self.app.stop()

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description="실시간 회의 평가 시스템")
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 1.0.0",
        help="버전 정보 출력",
    )
    args = parser.parse_args()
    
    ui = TerminalUI()
    ui.run()

if __name__ == "__main__":
    main() 