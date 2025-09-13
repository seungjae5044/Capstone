import logging
import os
import sys
import traceback
import threading
import time
from contextlib import contextmanager
from collections import deque
import numpy as np
import sounddevice as sd
import whisper_timestamped as whisper
from rx.subject import Subject
import rx.operators as ops


@contextmanager
def suppress_stdout():
    """Whisper 로그를 억제하는 함수"""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


class RealtimeSTT:
    def __init__(self, model="small", device='cpu', sample_rate=16000):
        self.sample_rate = sample_rate
        self.device = device
        
        # Whisper 모델 로드
        print(f"🤖 Whisper {model} 모델 로드 중...")
        self.model = whisper.load_model(model, device=device)
        print("✅ 모델 로드 완료")
        
        # 오디오 버퍼 설정
        self.chunk_duration = 2.0  # 2초 단위로 처리
        self.chunk_size = int(self.sample_rate * self.chunk_duration)
        self.audio_buffer = deque(maxlen=self.chunk_size * 3)  # 6초 버퍼
        
        # 스트리밍 설정
        self.stream_subject = Subject()
        self.is_recording = False
        
        # 과거 텍스트를 위한 컨텍스트 버퍼
        self.context_buffer = ""
        self.max_context_length = 200  # 컨텍스트 최대 길이
        
        # 오디오 스트림 설정
        self.audio_stream = None
        
    def audio_callback(self, indata, frames, time_info, status):
        """오디오 콜백 함수"""
        if status:
            print(f"⚠️ 오디오 상태: {status}")
        
        # 모노 오디오로 변환 및 정규화
        audio_data = indata[:, 0] if indata.ndim > 1 else indata
        self.audio_buffer.extend(audio_data)
        
        # 버퍼가 충분히 찼을 때 처리
        if len(self.audio_buffer) >= self.chunk_size:
            audio_chunk = np.array(list(self.audio_buffer)[-self.chunk_size:])
            self.stream_subject.on_next(audio_chunk)
    
    def transcribe_chunk(self, audio_chunk):
        """오디오 청크를 텍스트로 변환"""
        try:
            # Whisper 입력 형식으로 변환
            audio = audio_chunk.astype(np.float32)
            
            # 30초로 패딩/트림 (Whisper 요구사항)
            audio = whisper.pad_or_trim(audio)
            
            # 음성 인식 수행
            with suppress_stdout():
                result = whisper.transcribe(
                    self.model,
                    audio,
                    #initial_prompt=self.context_buffer,
                    verbose=True,
                    language="ko"  # 한국어로 설정 (필요에 따라 변경)
                )
            
            # 결과 텍스트 추출
            text = result.get("text", "").strip()
            
            if text:
                # 컨텍스트 버퍼 업데이트
                self.context_buffer = (self.context_buffer + " " + text)[-self.max_context_length:]
                return text
            
        except Exception as e:
            print(f"❌ 음성 인식 오류: {e}")
        
        return None
    
    def start_recording(self):
        """실시간 녹음 및 STT 시작"""
        if self.is_recording:
            print("⚠️ 이미 녹음 중입니다.")
            return
        
        print("🎙️ 실시간 STT 시작...")
        print("🛑 종료하려면 Ctrl+C를 누르세요")
        
        # RxPY 스트림 설정
        self.stream_subject.pipe(
            ops.do_action(lambda x: print("🔊 오디오 청크 수신됨")),
            ops.map(self.transcribe_chunk),
            ops.filter(lambda x: x is not None),  # None 결과 필터링
            ops.distinct_until_changed(),  # 중복 결과 제거
        ).subscribe(
            on_next=self.on_transcription,
            on_error=self.on_error
        )
        
        # 오디오 스트림 시작
        try:
            self.audio_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=self.audio_callback,
                blocksize=int(self.sample_rate * 0.1),  # 100ms 블록
                device=None  # 기본 마이크 사용
            )
            
            self.audio_stream.start()
            self.is_recording = True
            
            print("✅ 녹음 시작됨")
            
        except Exception as e:
            print(f"❌ 오디오 스트림 시작 실패: {e}")
            return False
        
        return True
    
    def stop_recording(self):
        """녹음 중지"""
        if not self.is_recording:
            return
        
        print("\n🛑 녹음 중지 중...")
        
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
        
        self.is_recording = False
        print("✅ 녹음 중지됨")
    
    def on_transcription(self, text):
        """음성 인식 결과 처리"""
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] 📝 {text}")
    
    def on_error(self, error):
        """에러 처리"""
        print(f"❌ 오류 발생: {error}")
        traceback.print_exc()


def main():
    """메인 함수"""
    # whisper-timestamped 경고 억제
    logging.getLogger("whisper_timestamped").setLevel(logging.ERROR)
    
    # STT 시스템 초기화
    # 모델 크기: tiny < base < small < medium < large (정확도 증가, 속도 감소)
    # 디바이스: "cpu", "cuda" (GPU), "mps" (Apple Silicon)
    stt = RealtimeSTT(
        model="medium",  # 성능과 속도의 균형
        device="cpu",   # GPU 사용 시 "cuda" 또는 "mps"
        sample_rate=16000
    )
    
    # 녹음 시작
    if stt.start_recording():
        try:
            # 무한 루프로 대기
            while True:
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n🔄 종료 신호 감지됨...")
        finally:
            stt.stop_recording()
    
    print("👋 프로그램 종료")


if __name__ == "__main__":
    main()