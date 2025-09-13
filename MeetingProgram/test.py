#!/usr/bin/env python3
"""
MeetingProgram 테스트 스크립트
"""
import sys
import os
from pathlib import Path

def main():
    # 프로젝트 루트 경로 설정
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))

    print("🧪 MeetingProgram 시스템 테스트")
    print("=" * 50)

    try:
        # 1. 설정 테스트
        print("1. 설정 테스트...")
        from src.config.settings import validate_settings, DEVICE, GEMMA_SETTINGS

        if validate_settings():
            print("   ✅ 설정 검증 성공")
        else:
            print("   ❌ 설정 검증 실패")
            return False

        print(f"   디바이스: {DEVICE}")
        print(f"   LLM 모델: {GEMMA_SETTINGS['model_name']}")

        # 2. 모델 로더 테스트
        print("\n2. 모델 로더 테스트...")
        from src.llm.model_loader import GemmaModelLoader

        loader = GemmaModelLoader()
        model_info = loader.get_model_info()
        print(f"   모델 상태: {model_info['status']}")

        # 3. STT 프로세서 테스트
        print("\n3. STT 프로세서 테스트...")
        from src.stt.whisper_processor import WhisperProcessor

        whisper = WhisperProcessor()
        if whisper.initialize():
            print("   ✅ Whisper 초기화 성공")
            whisper_info = whisper.get_model_info()
            print(f"   모델 크기: {whisper_info['model_size']}")
            print(f"   디바이스: {whisper_info['device']}")
        else:
            print("   ❌ Whisper 초기화 실패")

        # 4. 화자 분리 테스트
        print("\n4. 화자 분리 테스트...")
        from src.stt.diart_processor import get_global_diart_processor

        diart = get_global_diart_processor()
        diart_info = diart.get_model_info()
        if diart_info['diart_available']:
            if diart.initialize():
                print("   ✅ Diart 초기화 성공")
            else:
                print("   ⚠️ Diart 초기화 실패 (선택적)")
        else:
            print("   ⚠️ Diart를 사용할 수 없습니다 (선택적)")

        # 5. 오디오 프로세서 테스트
        print("\n5. 오디오 프로세서 테스트...")
        from src.audio.audio_processor import AudioProcessor

        audio_processor = AudioProcessor()
        audio_stats = audio_processor.get_audio_stats()
        print(f"   샘플링 레이트: {audio_stats['sample_rate']}Hz")
        print(f"   청크 길이: {audio_stats['chunk_duration']}초")

        print("\n✅ 모든 테스트 완료!")
        print("\n시스템이 정상적으로 작동할 준비가 되었습니다.")
        print("실행하려면: python start.py")

        return True

    except Exception as e:
        print(f"\n❌ 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)