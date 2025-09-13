import sounddevice as sd
import numpy as np
from rx.subject import Subject
import time

sample_rate = 16000
stream_subject = Subject()

def callback(indata, frames, time_info, status):
    stream_subject.on_next(indata.copy())

# sounddevice InputStream
with sd.InputStream(samplerate=sample_rate, channels=1, callback=callback):
    print("🎙️ 마이크 수신 시작")
    stream_subject.subscribe(lambda data: print("🟢 오디오 들어옴:", data.shape))
    time.sleep(10)