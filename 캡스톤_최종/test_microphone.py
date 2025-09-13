#!/usr/bin/env python3
"""
마이크 테스트 스크립트
- 마이크 목록 확인
- 마이크 권한 테스트
- 기본 설정 확인
"""

import os
import sys

import numpy as np
import sounddevice as sd

sys.path.append(os.path.join(os.path.dirname(__file__), 'diart'))

from microphone_utils import list_microphones, test_microphone

def main():
    print("🎤 마이크 진단 테스트")
    print("=" * 50)
    
    # 1. 사용 가능한 마이크 목록
    print("\n1️⃣ 사용 가능한 마이크 장치:")
    mics = list_microphones()
    
    if not mics:
        print("❌ 사용 가능한 마이크를 찾을 수 없습니다.")
        return
    
    for mic in mics:
        print(f"   ID {mic['id']}: {mic['name']} ({mic['channels']}채널, {mic['samplerate']}Hz)")
    
    # 2. 기본 장치 확인
    print(f"\n2️⃣ 기본 입력 장치:")
    try:
        default_device = sd.query_devices(kind='input')
        print(f"   이름: {default_device['name']}")
        print(f"   채널: {default_device['max_input_channels']}")
        print(f"   샘플레이트: {default_device['default_samplerate']}")
    except Exception as e:
        print(f"   ❌ 기본 장치 조회 실패: {e}")
    
    # 3. 마이크 권한 테스트
    print(f"\n3️⃣ 마이크 권한 테스트:")
    try:
        # 짧은 테스트 녹음
        print("   3초 테스트 녹음 중...")
        recording = sd.rec(int(3 * 16000), samplerate=16000, channels=1, dtype=np.float32)
        sd.wait()
        
        rms = np.sqrt(np.mean(recording ** 2))
        print(f"   ✅ 녹음 성공! RMS: {rms:.4f}")
        
        if rms > 0.001:
            print("   ✅ 마이크 입력이 감지됩니다.")
        else:
            print("   ⚠️ 마이크 입력이 매우 작습니다. 볼륨을 확인하세요.")
            
    except Exception as e:
        print(f"   ❌ 마이크 권한 테스트 실패: {e}")
        print("   💡 시스템 설정에서 마이크 권한을 확인하세요.")
    
    # 4. 첫 번째 마이크로 상세 테스트
    if mics:
        print(f"\n4️⃣ 첫 번째 마이크 상세 테스트:")
        first_mic = mics[0]
        print(f"   테스트 대상: {first_mic['name']}")
        
        success = test_microphone(first_mic, duration=2.0)
        if success:
            print("   ✅ 마이크가 정상적으로 작동합니다!")
        else:
            print("   ❌ 마이크 테스트 실패")
    
    print(f"\n" + "=" * 50)
    print("마이크 진단 완료")

if __name__ == "__main__":
    main()