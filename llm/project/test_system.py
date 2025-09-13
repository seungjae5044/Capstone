#!/usr/bin/env python3
"""
시스템 테스트 스크립트
"""

import sys
import time
from pathlib import Path

# 프로젝트 루트 추가
sys.path.append(str(Path(__file__).parent))

from communication import CommunicationManager, TranscriptionMessage, EvaluationMessage, SpeakerStats
from report_generator import ReportGenerator

def test_communication():
    """통신 시스템 테스트"""
    print("🧪 통신 시스템 테스트...")
    
    comm = CommunicationManager()
    comm.start()
    
    # 테스트 메시지 전송
    test_msg = TranscriptionMessage(
        text="안녕하세요, 테스트 메시지입니다.",
        speaker_id="speaker_0",
        timestamp=time.time(),
        confidence=0.9
    )
    
    comm.send_transcription(test_msg)
    
    # 메시지 수신 테스트
    received = comm.receive_transcription(timeout=2.0)
    
    if received and received.text == test_msg.text:
        print("✅ 통신 테스트 성공")
    else:
        print("❌ 통신 테스트 실패")
    
    comm.stop()

def test_report_generation():
    """보고서 생성 테스트"""
    print("🧪 보고서 생성 테스트...")
    
    # 테스트 데이터
    test_speaker_stats = {
        'speaker_0': {
            'total_sentences': 15,
            'avg_topic_relevance': 7.5,
            'avg_novelty': 6.8,
            'contribution_ratio': 40.0
        },
        'speaker_1': {
            'total_sentences': 12,
            'avg_topic_relevance': 8.2,
            'avg_novelty': 7.1,
            'contribution_ratio': 60.0
        }
    }
    
    test_meeting_data = {
        'config': {
            'meeting_topic': '테스트 회의',
            'num_participants': 2
        }
    }
    
    test_summary = "테스트 회의의 요약입니다. 주요 논의 사항과 결론을 포함합니다."
    
    try:
        generator = ReportGenerator()
        report_path = generator.generate_report(test_meeting_data, test_speaker_stats, test_summary)
        print(f"✅ 보고서 생성 성공: {report_path}")
        return True
    except Exception as e:
        print(f"❌ 보고서 생성 실패: {e}")
        return False

def test_web_interface():
    """웹 인터페이스 테스트"""
    print("🧪 웹 인터페이스 테스트...")
    
    try:
        from web_interface import WebInterface
        
        comm = CommunicationManager()
        web = WebInterface(comm)
        
        print("✅ 웹 인터페이스 초기화 성공")
        return True
    except Exception as e:
        print(f"❌ 웹 인터페이스 테스트 실패: {e}")
        return False

def test_imports():
    """필수 모듈 import 테스트"""
    print("🧪 모듈 import 테스트...")
    
    try:
        import fastapi
        import uvicorn
        import matplotlib
        import numpy
        print("✅ 필수 모듈 import 성공")
        return True
    except ImportError as e:
        print(f"❌ 모듈 import 실패: {e}")
        return False

def main():
    """전체 테스트 실행"""
    print("🧪 시스템 테스트 시작")
    print("=" * 50)
    
    tests = [
        ("모듈 Import", test_imports),
        ("통신 시스템", test_communication),
        ("웹 인터페이스", test_web_interface),
        ("보고서 생성", test_report_generation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📝 {test_name} 테스트 실행 중...")
        if test_func():
            passed += 1
        time.sleep(1)
    
    print("\n" + "=" * 50)
    print(f"📊 테스트 결과: {passed}/{total} 통과")
    
    if passed == total:
        print("🎉 모든 테스트 통과! 시스템이 정상 작동합니다.")
    else:
        print("⚠️  일부 테스트 실패. 설정을 확인해주세요.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 