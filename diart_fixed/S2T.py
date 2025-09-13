import os
import sys
from whisper_timestamped import load_model, transcribe
import sounddevice as sd
import numpy as np
import torch
import threading
import time
from pynput import keyboard
from datetime import datetime

class SimpleSpeechToText:
    def __init__(self, model_size="medium", device='cpu', language='ko'):
        """
        간단한 음성-텍스트 변환기
        
        Args:
            model_size: whisper 모델 크기 ("tiny", "base", "small", "medium", "large")
            device: 사용할 디바이스 ("cpu", "cuda", "mps")
            language: 인식할 언어 코드 (예: "ko" for Korean)
        """
        print(f"Whisper 모델 로딩 중... ({model_size})")
        
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.language = language
        self.model = load_model(model_size, device=device)
        self.sample_rate = 16000
        self._buffer = ""
        
        print(f"모델 로딩 완료! (디바이스: {device})")
    
    def transcribe_audio(self, audio_data):
        """오디오 데이터를 텍스트로 변환"""
        if audio_data is None or len(audio_data) == 0:
            return ""
        try:
            # 오디오 데이터 전처리
            if len(audio_data.shape) > 1:
                audio_data = audio_data.flatten()
            
            # Whisper는 float32 형식을 요구
            audio_data = audio_data.astype(np.float32)
            
            # 무음 체크  
            if np.abs(audio_data).max() < 0.01:
                return ""
            
            # Whisper로 변환
            result = transcribe(self.model, audio_data, language=self.language, initial_prompt=self._buffer, verbose=False)
            text = ' '.join([segment['text'] for segment in result["segments"]]).strip()
            self._buffer += " " + text
            return text
            
        except Exception as e:
            print(f"변환 오류: {e}")
            return ""
    
    def start_streaming_transcription(self, chunk_duration=2.0):
        """실시간 스트리밍 방식으로 음성을 인식하고 변환"""
        print("실시간 음성 인식을 시작합니다. (Ctrl+C로 종료, 's' 키로 저장 및 종료)")
        print("-" * 50)

        buffer = []
        lock = threading.Lock()
        recording = True
        full_transcript = ""

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"Stream 상태: {status}")
            with lock:
                buffer.append(indata.copy())

        def transcriber():
            nonlocal full_transcript, recording
            while recording:
                time.sleep(chunk_duration)
                with lock:
                    if not buffer:
                        continue
                    audio_chunk = np.concatenate(buffer, axis=0).flatten()
                    buffer.clear()
                text = self.transcribe_audio(audio_chunk)
                if text:
                    full_transcript += text + " "
                    print(text + "\n", flush=True)

        def key_listener():
            nonlocal recording
            def on_press(key):
                try:
                    if key.char == 's':
                        recording = False
                        return False
                except AttributeError:
                    pass
            with keyboard.Listener(on_press=on_press) as listener:
                listener.join()

        try:
            stream = sd.InputStream(callback=audio_callback,
                                    channels=1,
                                    samplerate=self.sample_rate,
                                    dtype='float32',
                                    blocksize=int(self.sample_rate * 0.5))
            stream.start()
            transcribe_thread = threading.Thread(target=transcriber)
            transcribe_thread.start()
            keyboard_thread = threading.Thread(target=key_listener, daemon=True)
            keyboard_thread.start()

            while recording:
                time.sleep(0.1)

            # 종료 후 정리 및 저장
            stream.stop()
            stream.close()
            transcribe_thread.join()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"transcript_{timestamp}.txt"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(full_transcript.strip())
            print(f"전체 텍스트가 {filename}에 저장되었습니다.")

        except KeyboardInterrupt:
            print("\n인식을 종료합니다.")
            recording = False
            stream.stop()
            stream.close()


# 실행 진입점: 직접 실행 시 스트리밍 변환 시작
if __name__ == "__main__":
    stt = SimpleSpeechToText(model_size="small", device="cpu")  # 또는 "cuda", "cpu"
    stt.start_streaming_transcription(chunk_duration=2.0)