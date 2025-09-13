#!/usr/bin/env python3
"""
마이크 입력 유틸리티
- 마이크 장치 감지 및 선택
- 실시간 오디오 스트림 최적화
"""
import sounddevice as sd
import numpy as np
from typing import List, Dict, Optional

def list_microphones() -> List[Dict]:
    """사용 가능한 마이크 장치 목록 반환"""
    devices = sd.query_devices()
    microphones = []
    
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:  # 입력 장치인지 확인
            microphones.append({
                'id': i,
                'name': device['name'],
                'channels': device['max_input_channels'],
                'samplerate': device['default_samplerate']
            })
    
    return microphones

def select_microphone() -> Optional[Dict]:
    """사용자가 마이크를 선택하도록 함"""
    mics = list_microphones()
    
    if not mics:
        print("❌ 사용 가능한 마이크를 찾을 수 없습니다.")
        return None
    
    print("\n🎤 사용 가능한 마이크 장치:")
    for mic in mics:
        print(f"  {mic['id']}: {mic['name']} ({mic['channels']}채널)")
    
    try:
        # 유효한 장치 ID들을 수집
        valid_ids = [mic['id'] for mic in mics]
        
        choice = input(f"\n마이크 선택 ({'-'.join(map(str, valid_ids))}, 기본값=기본 장치): ").strip()
        if not choice:
            return None  # 기본 장치 사용
        
        device_id = int(choice)
        
        # 선택한 ID가 실제 마이크 목록에 있는지 확인
        selected_mic = next((mic for mic in mics if mic['id'] == device_id), None)
        if selected_mic:
            return selected_mic
        else:
            print("❌ 잘못된 선택, 기본 장치를 사용합니다.")
            return None
    except (ValueError, EOFError, KeyboardInterrupt):
        return None

def test_microphone(device_info: Optional[Dict] = None, duration: float = 3.0):
    """마이크 테스트"""
    print(f"\n🔊 마이크 테스트 중... ({duration}초)")
    print("💬 아무 말이나 해보세요!")
    
    try:
        # 장치 정보가 있으면 해당 장치의 채널 수 사용
        if device_info:
            device_id = device_info['id']
            channels = min(device_info['channels'], 1)  # 최대 1채널만 사용
            samplerate = int(device_info['samplerate'])
        else:
            device_id = None
            channels = 1
            samplerate = 16000
        
        print(f"🔧 테스트 설정: 장치 {device_id}, {channels}채널, {samplerate}Hz")
        
        # 오디오 녹음
        recording = sd.rec(
            int(duration * samplerate), 
            samplerate=samplerate, 
            channels=channels, 
            device=device_id,
            dtype=np.float32
        )
        sd.wait()  # 녹음 완료까지 대기
        
        # 볼륨 레벨 확인
        rms = np.sqrt(np.mean(recording ** 2))
        max_amplitude = np.max(np.abs(recording))
        
        print(f"📊 볼륨 레벨:")
        print(f"   RMS: {rms:.4f}")
        print(f"   Max: {max_amplitude:.4f}")
        
        if rms > 0.01:
            print("✅ 마이크가 정상적으로 작동합니다!")
            return True
        else:
            print("⚠️ 마이크 입력이 너무 작습니다. 볼륨을 확인해주세요.")
            return False
            
    except Exception as e:
        print(f"❌ 마이크 테스트 실패: {e}")
        
        # 기본 설정으로 재시도
        if device_info:
            print("🔄 기본 설정으로 재시도...")
            return test_microphone(None, duration)
        
        return False

def get_optimal_audio_settings() -> Dict:
    """최적의 오디오 설정 반환"""
    return {
        'samplerate': 16000,
        'channels': 1,
        'dtype': np.float32,
        'blocksize': 1024,  # 낮은 지연 시간
        'latency': 'low'
    }