#!/usr/bin/env python3
"""
Diart 환경에서 실행되는 음성 인식 및 화자 분리 프로세스
conda activate diart 환경에서 실행
"""

import numpy as np
import sounddevice as sd
import threading
import time
import wave
import tempfile
import os
from typing import List, Dict, Optional
import sys
from pathlib import Path

# 프로젝트 루트 경로 추가
project_root = Path(__file__).parent
sys.path.append(str(project_root))

try:
    from faster_whisper import WhisperModel
    import diart.operators as dops
    from diart.sources import MicrophoneAudioSource
    from diart.blocks import OnlineSpeakerDiarization
    from diart.pipelines import OnlineSpeakerDiarizationPipeline
    import rx.operators as ops
    from rx import interval
except ImportError as e:
    print(f"필요한 라이브러리를 import할 수 없습니다: {e}")
    print("conda activate diart 환경에서 실행하세요.")
    sys.exit(1)

from communication import CommunicationManager, TranscriptionMessage

class DiartAudioProcessor:
    """Diart를 사용한 실시간 음성 처리"""
    
    def __init__(self, comm_manager: CommunicationManager):
        self.comm_manager = comm_manager
        self.whisper_model = None
        self.diarization_pipeline = None
        self.audio_buffer = []
        self.sample_rate = 16000
        self.chunk_duration = 3.0  # 3초 단위로 처리
        self.is_running = False
        
        # 화자 색상 매핑
        self.speaker_colors = {
            'speaker_0': '\033[91m',  # 빨간색
            'speaker_1': '\033[92m',  # 초록색
            'speaker_2': '\033[94m',  # 파란색
            'speaker_3': '\033[95m',  # 마젠타
            'speaker_4': '\033[96m',  # 시안
        }
        self.reset_color = '\033[0m'
        
    def initialize_models(self):
        """모델 초기화"""
        print("Whisper 모델 로딩 중...")
        try:
            # Whisper 모델 로드 (더 빠른 모델 사용)
            self.whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
            print("✓ Whisper 모델 로드 완료")
        except Exception as e:
            print(f"✗ Whisper 모델 로드 실패: {e}")
            return False
            
        print("Diart 화자 분리 모델 로딩 중...")
        try:
            # Diart 파이프라인 설정
            self.diarization_pipeline = OnlineSpeakerDiarizationPipeline()
            print("✓ Diart 모델 로드 완료")
        except Exception as e:
            print(f"✗ Diart 모델 로드 실패: {e}")
            return False
            
        return True
    
    def start_recording(self):
        """실시간 녹음 시작"""
        self.is_running = True
        
        try:
            # 마이크 오디오 소스 설정
            source = MicrophoneAudioSource(self.sample_rate)
            
            # Diart 파이프라인 실행
            stream = self.diarization_pipeline(source)
            
            # 실시간 처리
            stream.subscribe(
                on_next=self._process_audio_chunk,
                on_error=lambda e: print(f"오디오 처리 오류: {e}"),
                on_completed=lambda: print("오디오 처리 완료")
            )
            
            print("🎤 실시간 음성 인식 시작 (Ctrl+C로 중지)")
            
            # 메인 루프
            while self.is_running:
                # 제어 명령 확인
                control = self.comm_manager.receive_control()
                if control and control['command'] == 'stop':
                    break
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n⏹️  녹음 중지")
        except Exception as e:
            print(f"녹음 오류: {e}")
        finally:
            self.stop_recording()
    
    def _process_audio_chunk(self, diarization_result):
        """오디오 청크 처리"""
        try:
            # 화자 분리 결과에서 세그먼트 추출
            for segment, track, speaker in diarization_result.itertracks(yield_label=True):
                if segment.duration < 0.5:  # 0.5초 미만 세그먼트는 건너뛰기
                    continue
                    
                # 해당 세그먼트의 오디오 추출 및 텍스트 변환
                audio_segment = self._extract_audio_segment(segment)
                if audio_segment is not None:
                    text = self._transcribe_audio(audio_segment)
                    if text.strip():
                        # 화자 ID 정규화
                        speaker_id = f"speaker_{speaker}" if not speaker.startswith('speaker_') else speaker
                        
                        # 터미널에 색상으로 출력
                        color = self.speaker_colors.get(speaker_id, '')
                        print(f"{color}[{speaker_id}] {text}{self.reset_color}")
                        
                        # 통신 매니저로 전송
                        msg = TranscriptionMessage(
                            text=text,
                            speaker_id=speaker_id,
                            timestamp=time.time(),
                            confidence=0.8  # 임시 confidence
                        )
                        self.comm_manager.send_transcription(msg)
                        
        except Exception as e:
            print(f"오디오 청크 처리 오류: {e}")
    
    def _extract_audio_segment(self, segment):
        """세그먼트에서 오디오 추출"""
        # 실제 구현에서는 더 정교한 오디오 세그먼트 추출이 필요
        # 현재는 간단한 버퍼 기반 추출
        return None  # 임시로 None 반환
    
    def _transcribe_audio(self, audio_data):
        """오디오를 텍스트로 변환"""
        try:
            # 임시 파일로 저장
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                # 오디오 데이터를 WAV 파일로 저장
                self._save_audio_to_wav(audio_data, temp_file.name)
                
                # Whisper로 텍스트 변환
                segments, info = self.whisper_model.transcribe(temp_file.name, language="ko")
                text = " ".join([segment.text for segment in segments])
                
                # 임시 파일 삭제
                os.unlink(temp_file.name)
                
                return text.strip()
                
        except Exception as e:
            print(f"음성 인식 오류: {e}")
            return ""
    
    def _save_audio_to_wav(self, audio_data, filename):
        """오디오 데이터를 WAV 파일로 저장"""
        with wave.open(filename, 'wb') as wav_file:
            wav_file.setnchannels(1)  # 모노
            wav_file.setsampwidth(2)  # 16비트
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_data.tobytes())
    
    def process_file(self, audio_file_path: str):
        """파일 기반 처리 (테스트용)"""
        print(f"파일 처리 시작: {audio_file_path}")
        
        try:
            # Whisper로 전체 파일 처리
            segments, info = self.whisper_model.transcribe(audio_file_path, language="ko")
            
            # 간단한 화자 분리 시뮬레이션 (실제로는 Diart 사용)
            speaker_count = 0
            for i, segment in enumerate(segments):
                # 임시로 번갈아가며 화자 할당
                speaker_id = f"speaker_{i % 2}"
                text = segment.text.strip()
                
                if text:
                    # 터미널에 색상으로 출력
                    color = self.speaker_colors.get(speaker_id, '')
                    print(f"{color}[{speaker_id}] {text}{self.reset_color}")
                    
                    # 통신 매니저로 전송
                    msg = TranscriptionMessage(
                        text=text,
                        speaker_id=speaker_id,
                        timestamp=segment.start,
                        confidence=0.8
                    )
                    self.comm_manager.send_transcription(msg)
                    
                    # 실시간 시뮬레이션을 위한 딜레이
                    time.sleep(1)
                    
                    # 제어 명령 확인
                    control = self.comm_manager.receive_control()
                    if control and control['command'] == 'stop':
                        break
                        
        except Exception as e:
            print(f"파일 처리 오류: {e}")
    
    def stop_recording(self):
        """녹음 중지"""
        self.is_running = False
        print("🛑 음성 처리 중지됨")

def main():
    """메인 함수"""
    if len(sys.argv) > 1:
        # 통신 관리자는 별도 프로세스에서 생성된 것을 받아야 함
        print("diart_process.py는 메인 프로세스에서 시작되어야 합니다.")
        return
    
    print("Diart 음성 처리 프로세스 시작")
    
    # 간단한 테스트
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        print("✓ 모델 로드 테스트 성공")
    except Exception as e:
        print(f"✗ 모델 로드 테스트 실패: {e}")

if __name__ == "__main__":
    main() 