#!/usr/bin/env python3
"""
Diart 환경용 독립 실행 스크립트
conda activate diart 환경에서 실행
"""

import sys
import argparse
from pathlib import Path
import multiprocessing as mp
import time

# 프로젝트 루트 추가
sys.path.append(str(Path(__file__).parent))

from diart_process import DiartAudioProcessor
from communication import CommunicationManager

def main():
    parser = argparse.ArgumentParser(description='Diart 음성 처리 프로세스')
    parser.add_argument('--file', type=str, help='처리할 오디오 파일 경로')
    parser.add_argument('--mic', action='store_true', help='실시간 마이크 입력 사용')
    
    args = parser.parse_args()
    
    # 통신 매니저 생성
    comm_manager = CommunicationManager()
    comm_manager.start()
    
    # 프로세서 초기화
    processor = DiartAudioProcessor(comm_manager)
    
    # 모델 초기화
    if not processor.initialize_models():
        print("모델 초기화 실패")
        return
    
    try:
        if args.file:
            # 파일 처리 모드
            processor.process_file(args.file)
        elif args.mic:
            # 실시간 마이크 모드
            processor.start_recording()
        else:
            # 기본값으로 data1.wav 파일 처리
            default_file = Path(__file__).parent.parent / "data1.wav"
            if default_file.exists():
                processor.process_file(str(default_file))
            else:
                print(f"기본 파일을 찾을 수 없습니다: {default_file}")
                
    except KeyboardInterrupt:
        print("\n프로세스 중단됨")
    finally:
        processor.stop_recording()
        comm_manager.stop()

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main() 