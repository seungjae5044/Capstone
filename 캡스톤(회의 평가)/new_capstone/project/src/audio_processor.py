import os
import soundfile as sf
import numpy as np
import torch
from pyannote.audio import Pipeline
from transformers import pipeline
import redis
import json
import time

class AudioProcessor:
    def __init__(self, audio_file, redis_host='localhost', redis_port=6379):
        self.audio_file = audio_file
        self.redis_client = redis.Redis(host=redis_host, port=redis_port)
        
        # Whisper 모델 초기화
        device = "mps" if torch.backends.mps.is_available() else -1
        self.transcriber = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            device=device
        )
        
        # pyannote diarization 파이프라인 초기화 (환경변수 HF_TOKEN 사용)
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("환경변수 HF_TOKEN이 설정되지 않았습니다. Hugging Face 토큰을 설정하세요.")
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
    def process_audio(self):
        # 오디오 파일 로드
        audio, sample_rate = sf.read(self.audio_file)
        
        # 모노로 변환 (필요 시)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # pyannote Pipeline 호출: waveform(tensor) + sample_rate 전달
        waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        diarization = self.pipeline({"waveform": waveform, "sample_rate": sample_rate})
        
        # 각 세그먼트별로 처리 (speaker 라벨 포함)
        for segment, _, speaker in diarization.itertracks(yield_label=True):
            start_time = segment.start
            end_time = segment.end
            
            # 해당 세그먼트의 오디오 추출
            segment_audio = audio[int(start_time * sample_rate):int(end_time * sample_rate)]
            
            # Whisper로 텍스트 변환 (sampling_rate 명시)
            try:
                result = self.transcriber({"array": segment_audio, "sampling_rate": sample_rate})
                text = result.get("text", "").strip()
            except Exception:
                text = ""
            
            # Redis에 결과 저장
            data = {
                "text": text,
                "speaker": speaker,
                "timestamp": time.time()
            }
            self.redis_client.rpush("transcription_queue", json.dumps(data))
            
    def run(self):
        self.process_audio() 