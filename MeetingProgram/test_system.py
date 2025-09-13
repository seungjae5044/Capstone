#!/usr/bin/env python3
"""
MeetingProgram 시스템 테스트
모든 주요 컴포넌트의 기능을 확인
"""
import sys
from pathlib import Path

# 프로젝트 루트를 Python path에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import logging
import numpy as np
from datetime import datetime

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """모든 주요 모듈 import 테스트"""
    try:
        print("🔍 모듈 import 테스트...")

        from src.config.settings import GEMMA_SETTINGS, WHISPER_SETTINGS
        from src.llm.model_loader import get_global_model_loader
        from src.llm.evaluator import get_global_evaluator
        from src.stt.whisper_processor import get_global_whisper_processor
        from src.stt.diart_processor import get_global_diart_processor
        from src.core.session_manager import SessionManager
        from src.utils.websocket_manager import get_websocket_manager

        print("✅ 모든 모듈 import 성공!")
        return True

    except Exception as e:
        print(f"❌ Import 실패: {e}")
        return False

def test_gemma_model():
    """Google Gemma-3-270M 모델 테스트"""
    try:
        print("\n🤖 Gemma-3-270M 모델 테스트...")

        from src.llm.model_loader import get_global_model_loader
        loader = get_global_model_loader()

        # 모델 로드 테스트
        model, tokenizer = loader.load_model()

        # 간단한 추론 테스트
        test_prompt = "회의에서 중요한 것은"
        inputs = tokenizer(test_prompt, return_tensors="pt")

        with loader.inference_context():
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )

        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"✅ Gemma 모델 추론 성공: '{result}'")
        return True

    except Exception as e:
        print(f"❌ Gemma 모델 테스트 실패: {e}")
        return False

def test_audio_processing():
    """오디오 처리 테스트"""
    try:
        print("\n🎵 오디오 처리 테스트...")

        from src.audio.audio_processor import AudioProcessor
        processor = AudioProcessor()

        # 더미 오디오 데이터 생성 (2초, 16kHz)
        dummy_audio = np.random.random(32000) * 0.1

        # 오디오 전처리 테스트
        processed = processor.preprocess_audio(dummy_audio)

        print(f"✅ 오디오 처리 성공: {len(processed)} 샘플")
        return True

    except Exception as e:
        print(f"❌ 오디오 처리 테스트 실패: {e}")
        return False

def test_whisper_stt():
    """Whisper STT 테스트"""
    try:
        print("\n🗣️ Whisper STT 테스트...")

        from src.stt.whisper_processor import get_global_whisper_processor
        processor = get_global_whisper_processor()

        if processor.initialize():
            # 더미 오디오로 STT 테스트
            dummy_audio = np.random.random(16000) * 0.1  # 1초
            result = processor.transcribe_audio_chunk(dummy_audio)

            print(f"✅ Whisper STT 성공: {result}")
            return True
        else:
            print("⚠️ Whisper 초기화 실패")
            return False

    except Exception as e:
        print(f"❌ Whisper STT 테스트 실패: {e}")
        return False

def test_speaker_diarization():
    """화자 분리 테스트"""
    try:
        print("\n👥 화자 분리 테스트...")

        from src.stt.diart_processor import get_global_diart_processor
        processor = get_global_diart_processor()

        # 더미 오디오로 화자 분리 테스트
        dummy_audio = np.random.random(32000) * 0.1  # 2초
        segments = processor.process_audio_chunk(dummy_audio)

        print(f"✅ 화자 분리 성공: {len(segments)}개 세그먼트")
        for seg in segments:
            print(f"   화자 {seg['speaker_id']}: {seg['start_time']:.1f}s-{seg['end_time']:.1f}s")

        return True

    except Exception as e:
        print(f"❌ 화자 분리 테스트 실패: {e}")
        return False

def test_evaluation():
    """LLM 평가 테스트"""
    try:
        print("\n📊 LLM 평가 테스트...")

        from src.llm.evaluator import get_global_evaluator
        evaluator = get_global_evaluator()

        if evaluator.initialize("인공지능 기술 발전"):
            # 평가 테스트
            result = evaluator.evaluate_statement(
                "딥러닝 기술의 발전으로 자연어 처리 성능이 크게 향상되었습니다",
                "speaker_1"
            )

            print(f"✅ 평가 성공:")
            print(f"   주제 연관성: {result.topic_relevance:.1f}/10")
            print(f"   신규성: {result.novelty:.1f}/10")
            print(f"   화자: {result.speaker_id}")

            return True
        else:
            print("⚠️ 평가기 초기화 실패")
            return False

    except Exception as e:
        print(f"❌ LLM 평가 테스트 실패: {e}")
        return False

def test_session_manager():
    """세션 매니저 테스트"""
    try:
        print("\n⚙️ 세션 매니저 테스트...")

        from src.core.session_manager import SessionManager
        manager = SessionManager()

        print("✅ 세션 매니저 초기화 성공")
        print(f"   오디오 프로세서: {'✅' if manager.audio_processor else '❌'}")
        print(f"   Whisper 프로세서: {'✅' if manager.whisper_processor else '❌'}")
        print(f"   Diart 프로세서: {'✅' if manager.diart_processor else '❌'}")
        print(f"   평가기: {'✅' if manager.evaluator else '❌'}")

        return True

    except Exception as e:
        print(f"❌ 세션 매니저 테스트 실패: {e}")
        return False

def main():
    """메인 테스트 실행"""
    print("🚀 MeetingProgram 시스템 테스트 시작")
    print("=" * 50)

    tests = [
        ("모듈 Import", test_imports),
        ("Gemma-3-270M 모델", test_gemma_model),
        ("오디오 처리", test_audio_processing),
        ("Whisper STT", test_whisper_stt),
        ("화자 분리", test_speaker_diarization),
        ("LLM 평가", test_evaluation),
        ("세션 매니저", test_session_manager),
    ]

    passed = 0
    total = len(tests)

    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {name} 테스트 중 예외 발생: {e}")

    print("\n" + "=" * 50)
    print(f"🎯 테스트 결과: {passed}/{total} 통과")

    if passed == total:
        print("🎉 모든 테스트 통과! 시스템이 정상 작동합니다.")
        print("\n✅ 주요 기능:")
        print("   🤖 Google Gemma-3-270M 기반 회의 평가")
        print("   🍎 Apple Silicon MPS 가속 지원")
        print("   🎤 실시간 음성 인식 (Whisper)")
        print("   👥 화자 분리 (Diart/Dummy)")
        print("   🌐 웹 인터페이스 (FastAPI)")
        print("   📊 실시간 평가 및 통계")

        print("\n🚀 웹 애플리케이션 실행:")
        print("   cd /Users/seungjaejeon/workspace/캡스톤/MeetingProgram")
        print("   python start.py")
        print("   브라우저에서 http://localhost:8000 접속")

    else:
        print(f"⚠️ {total - passed}개 테스트 실패. 문제를 확인해주세요.")

if __name__ == "__main__":
    main()