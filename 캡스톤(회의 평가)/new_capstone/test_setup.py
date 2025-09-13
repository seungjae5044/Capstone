# 실행 전 환경 테스트
try:
    import diart
    print("✅ diart 설치됨")
except ImportError as e:
    print(f"❌ diart 설치 필요: {e}")

try:
    import whisper_timestamped as whisper
    print("✅ whisper-timestamped 설치됨")
except ImportError as e:
    print(f"❌ whisper-timestamped 설치 필요: pip install whisper-timestamped")

try:
    import rich
    print("✅ rich 설치됨")
except ImportError as e:
    print(f"❌ rich 설치 필요: pip install rich")

try:
    import rx
    print("✅ rx 설치됨")
except ImportError as e:
    print(f"❌ rx 설치 필요: pip install rx")

try:
    from diart.sources import MicrophoneAudioSource
    from diart import SpeakerDiarizationConfig
    
    config = SpeakerDiarizationConfig()
    print(f"✅ Sample rate: {config.sample_rate}")
    
    # 오디오 디바이스 테스트
    source = MicrophoneAudioSource(config.sample_rate, device=0)
    print("✅ 마이크 접근 성공")
    
except Exception as e:
    print(f"❌ 설정 오류: {e}")
    
try:
    from diart.sources import MicrophoneAudioSource
    from diart import SpeakerDiarizationConfig
    
    config = SpeakerDiarizationConfig()
    print(f"✅ Sample rate: {config.sample_rate}")
    
    # 오디오 디바이스 테스트
    source = MicrophoneAudioSource(config.sample_rate, device=0)
    print("✅ 마이크 접근 성공")
    
except Exception as e:
    print(f"❌ 설정 오류: {e}")