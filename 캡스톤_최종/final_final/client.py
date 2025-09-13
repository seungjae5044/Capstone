import sounddevice as sd
import numpy as np
import requests
import base64
import time

# 서버 설정
SERVER_URL = "http://localhost:8000/audio"
SAMPLE_RATE = 16000  # 서버와 동일한 샘플링 레이트
CHANNELS = 1          # 모노 채널
BLOCK_DURATION = 1.0  # 초당 전송 블록 (1초 단위)

# 오디오 버퍼 저장소
audio_buffer = np.array([], dtype=np.float32)

def callback(indata, frames, time, status):
    """실시간 오디오 입력 콜백 함수"""
    global audio_buffer
    audio_buffer = np.append(audio_buffer, indata[:, 0])

# 마이크 스트림 시작
stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    callback=callback,
    blocksize=int(SAMPLE_RATE * BLOCK_DURATION)
)

print("마이크 입력 시작... (CTRL+C로 종료)")
stream.start()

try:
    while True:
        # 버퍼에 충분한 데이터가 쌓일 때까지 대기
        time.sleep(BLOCK_DURATION)
        
        if len(audio_buffer) > 0:
            # 오디오 데이터를 base64로 인코딩
            audio_bytes = audio_buffer.tobytes()
            encoded_audio = base64.b64encode(audio_bytes).decode('utf-8')
            
            # 서버로 전송
            response = requests.post(
                SERVER_URL,
                json={
                    "audio_data": encoded_audio,
                    "sample_rate": SAMPLE_RATE
                }
            )
            
            print(f"서버 응답 ({len(audio_buffer)} samples):")
            print(response.json())
            
            # 버퍼 초기화
            audio_buffer = np.array([], dtype=np.float32)
            
except KeyboardInterrupt:
    print("\n녹음 중지")
finally:
    stream.stop()
    stream.close()
