"""
MeetingProgram 메인 애플리케이션
실시간 회의 평가 시스템
"""
import logging
import asyncio
import signal
import sys
from pathlib import Path
from typing import Optional
import click
import uvicorn
from datetime import datetime

# 프로젝트 루트 경로 설정
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import WEB_SETTINGS, validate_settings, create_directories
from src.api.web_app import app
from src.core.session_manager import SessionManager
from src.llm.model_loader import get_global_model_loader

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('meetingprogram.log')
    ]
)

logger = logging.getLogger(__name__)

class MeetingProgramApp:
    """메인 애플리케이션 클래스"""

    def __init__(self):
        self.session_manager = SessionManager()
        self.web_server = None
        self.is_running = False

        # 신호 처리
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info("🎯 MeetingProgram 초기화 완료")

    def _signal_handler(self, signum, frame):
        """시그널 핸들러"""
        logger.info(f"종료 신호 수신: {signum}")
        self.shutdown()

    async def initialize(self) -> bool:
        """애플리케이션 초기화"""
        try:
            logger.info("🚀 MeetingProgram 초기화 중...")

            # 설정 검증
            if not validate_settings():
                logger.error("❌ 설정 검증 실패")
                return False

            # 디렉토리 생성
            create_directories()

            # 모델 사전 로드 (선택적)
            try:
                model_loader = get_global_model_loader()
                logger.info("⚡ Google Gemma-3-270M 모델 사전 로드 중...")
                model_loader.load_model()
                logger.info("✅ 모델 사전 로드 완료")
            except Exception as e:
                logger.warning(f"⚠️ 모델 사전 로드 실패 (나중에 자동 로드됨): {e}")

            logger.info("✅ 애플리케이션 초기화 완료")
            return True

        except Exception as e:
            logger.error(f"❌ 초기화 실패: {e}")
            return False

    async def start_web_server(self):
        """웹 서버 시작"""
        try:
            config = uvicorn.Config(
                app,
                host=WEB_SETTINGS["host"],
                port=WEB_SETTINGS["port"],
                log_level=WEB_SETTINGS["log_level"],
                access_log=True
            )
            self.web_server = uvicorn.Server(config)

            logger.info(f"🌐 웹 서버 시작: http://{WEB_SETTINGS['host']}:{WEB_SETTINGS['port']}")
            await self.web_server.serve()

        except Exception as e:
            logger.error(f"❌ 웹 서버 시작 실패: {e}")
            raise

    async def run(self):
        """애플리케이션 실행"""
        try:
            # 초기화
            if not await self.initialize():
                return False

            self.is_running = True

            # 웹 서버 시작
            await self.start_web_server()

        except KeyboardInterrupt:
            logger.info("⏹️ 사용자에 의해 중단됨")
        except Exception as e:
            logger.error(f"❌ 실행 중 오류: {e}")
            return False
        finally:
            await self.cleanup()

        return True

    def shutdown(self):
        """애플리케이션 종료"""
        logger.info("🛑 애플리케이션 종료 중...")
        self.is_running = False

        if self.web_server:
            self.web_server.should_exit = True

    async def cleanup(self):
        """리소스 정리"""
        try:
            logger.info("🧹 리소스 정리 중...")

            # 세션 매니저 정리
            if self.session_manager:
                self.session_manager.cleanup()

            # 모델 로더 정리
            try:
                model_loader = get_global_model_loader()
                if model_loader.is_loaded:
                    model_loader.unload_model()
            except Exception as e:
                logger.warning(f"모델 언로드 실패: {e}")

            logger.info("✅ 리소스 정리 완료")

        except Exception as e:
            logger.error(f"❌ 리소스 정리 실패: {e}")

# CLI 인터페이스
@click.group()
def cli():
    """MeetingProgram - 실시간 회의 평가 시스템"""
    pass

@cli.command()
@click.option('--host', default='localhost', help='웹 서버 호스트')
@click.option('--port', default=8000, help='웹 서버 포트')
@click.option('--debug', is_flag=True, help='디버그 모드')
def run(host: str, port: int, debug: bool):
    """웹 서버 모드로 실행"""
    # 설정 오버라이드
    WEB_SETTINGS["host"] = host
    WEB_SETTINGS["port"] = port
    WEB_SETTINGS["debug"] = debug

    # 디버그 모드 설정
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        WEB_SETTINGS["log_level"] = "debug"

    print("🎯 MeetingProgram - 실시간 회의 평가 시스템")
    print("=" * 60)
    print(f"📍 웹 인터페이스: http://{host}:{port}")
    print(f"🧠 AI 모델: Google Gemma-3-270M")
    print(f"🎤 음성 인식: Whisper + Diart")
    print(f"💻 최적화: Apple Silicon MPS")
    print("=" * 60)

    # 애플리케이션 실행
    app_instance = MeetingProgramApp()
    try:
        asyncio.run(app_instance.run())
    except KeyboardInterrupt:
        print("\n⏹️ 프로그램이 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        sys.exit(1)

@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('--topic', default='일반 회의', help='회의 주제')
@click.option('--output', '-o', help='결과 저장 경로')
def process_file(audio_file: str, topic: str, output: Optional[str]):
    """오디오 파일 처리"""
    async def process():
        app_instance = MeetingProgramApp()

        try:
            if not await app_instance.initialize():
                return False

            logger.info(f"📁 파일 처리 시작: {audio_file}")

            # 파일 기반 세션 시작
            session_id = await app_instance.session_manager.start_session(
                topic=topic,
                participants=2,
                mode="file",
                audio_file_path=audio_file
            )

            # 처리 완료까지 대기
            while app_instance.session_manager.is_processing:
                await asyncio.sleep(1)

            # 결과 내보내기
            from src.llm.evaluator import get_global_evaluator
            evaluator = get_global_evaluator()
            results = evaluator.export_results()

            # 결과 저장
            if output:
                import json
                with open(output, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                logger.info(f"✅ 결과 저장: {output}")
            else:
                # 콘솔에 요약 출력
                stats = results["overall_stats"]
                print(f"\n📊 처리 결과:")
                print(f"   총 발언: {stats['total_evaluations']}개")
                print(f"   화자 수: {stats['total_speakers']}명")
                print(f"   평균 주제일치성: {stats['avg_topic_relevance']:.1f}/10")
                print(f"   평균 신규성: {stats['avg_novelty']:.1f}/10")

            return True

        except Exception as e:
            logger.error(f"❌ 파일 처리 실패: {e}")
            return False
        finally:
            await app_instance.cleanup()

    success = asyncio.run(process())
    if not success:
        sys.exit(1)

@cli.command()
def test():
    """시스템 테스트"""
    async def run_tests():
        print("🧪 시스템 테스트 시작...")

        app_instance = MeetingProgramApp()

        try:
            # 초기화 테스트
            print("1. 초기화 테스트...")
            if not await app_instance.initialize():
                print("❌ 초기화 실패")
                return False

            # 모델 테스트
            print("2. 모델 테스트...")
            from src.llm.model_loader import get_global_model_loader
            loader = get_global_model_loader()

            if loader.is_loaded:
                test_result = loader.test_generation("안녕하세요")
                print(f"   모델 응답: {test_result}")
            else:
                print("   모델이 로드되지 않음")

            # STT 테스트
            print("3. STT 테스트...")
            from src.stt.whisper_processor import get_global_whisper_processor
            whisper = get_global_whisper_processor()

            if whisper.initialize():
                print("   ✅ Whisper 초기화 성공")
            else:
                print("   ❌ Whisper 초기화 실패")

            # 화자 분리 테스트
            print("4. 화자 분리 테스트...")
            from src.stt.diart_processor import get_global_diart_processor
            diart = get_global_diart_processor()

            if diart.initialize():
                print("   ✅ Diart 초기화 성공")
            else:
                print("   ⚠️ Diart 초기화 실패 (선택적)")

            print("✅ 모든 테스트 완료")
            return True

        except Exception as e:
            print(f"❌ 테스트 실패: {e}")
            return False
        finally:
            await app_instance.cleanup()

    success = asyncio.run(run_tests())
    if not success:
        sys.exit(1)

@cli.command()
def info():
    """시스템 정보"""
    from src.config.settings import DEVICE, GEMMA_SETTINGS, WHISPER_SETTINGS, DIART_SETTINGS
    import torch
    import psutil

    print("🎯 MeetingProgram 시스템 정보")
    print("=" * 50)
    print(f"🖥️  디바이스: {DEVICE}")
    print(f"🧠 LLM 모델: {GEMMA_SETTINGS['model_name']}")
    print(f"🎤 STT 모델: Whisper {WHISPER_SETTINGS['model_size']}")
    print(f"👥 화자 분리: Diart")
    print(f"💾 메모리: {psutil.virtual_memory().total // (1024**3)}GB")

    if torch.backends.mps.is_available():
        print("⚡ Apple Silicon MPS: 사용 가능")
    else:
        print("⚡ Apple Silicon MPS: 사용 불가")

def main():
    """메인 진입점"""
    try:
        cli()
    except Exception as e:
        logger.error(f"메인 실행 실패: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()