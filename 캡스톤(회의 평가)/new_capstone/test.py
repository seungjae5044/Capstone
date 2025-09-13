import torchaudio
import sounddevice as sd

duration = 3  # 초
sample_rate = 16000

print("Recording...")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
sd.wait()
print("Recording done.")

print(audio.shape)  # (48000, 1) 이면 성공