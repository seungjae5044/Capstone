#!/usr/bin/env python3
"""
LLM 환경용 독립 실행 스크립트
conda activate llm 환경에서 실행
"""

import sys
from pathlib import Path
import multiprocessing as mp

# 프로젝트 루트 추가
sys.path.append(str(Path(__file__).parent))

from llm_process import LLMEvaluator
from communication import CommunicationManager

def main():
    # 통신 매니저 생성
    comm_manager = CommunicationManager()
    comm_manager.start()
    
    # 기본 설정
    comm_manager.set_config({
        'meeting_topic': '테스트 회의',
        'num_participants': 2
    })
    
    # 평가자 초기화
    evaluator = LLMEvaluator(comm_manager)
    
    # 모델 초기화
    if not evaluator.initialize_model():
        print("모델 초기화 실패")
        return
    
    try:
        # 평가 프로세스 시작
        evaluator.start_evaluation()
    except KeyboardInterrupt:
        print("\n프로세스 중단됨")
    finally:
        comm_manager.stop()

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main() 