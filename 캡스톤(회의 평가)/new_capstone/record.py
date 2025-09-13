#!/usr/bin/env python3
"""
마이크 녹음 테스트 스크립트
- 사용 가능한 오디오 디바이스 목록 출력
- 마이크로 실시간 녹음
- WAV 파일로 저장
"""

import sounddevice as sd
import numpy as np
import wave
import datetime
import os

def list_audio_devices():
    """사용 가능한 오디오 디바이스 목록 출력"""
    print("=== 사용 가능한 오디오 디바이스 ===")
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        device_type = []
        if device['max_input_channels'] > 0:
            device_type.append(f"{device['max_input_channels']} input")
        if device['max_output_channels'] > 0:
            device_type.append(f"{device['max_output_channels']} output")
        
        print(f"{i:2d}: {device['name']:<40} ({', '.join(device_type)})")
    print()

def record_audio(duration=5, sample_rate=44100, channels=1, device=None):
    """
    마이크로 오디오 녹음
    
    Args:
        duration (int): 녹음 시간 (초)
        sample_rate (int): 샘플링 레이트 (Hz)
        channels (int): 채널 수 (1=모노, 2=스테레오)
        device (int): 사용할 디바이스 ID (None=기본값)
    
    Returns:
        numpy.ndarray: 녹음된 오디오 데이터
    """
    print(f"=== 녹음 시작 ({duration}초) ===")
    if device is not None:
        print(f"사용 디바이스: {sd.query_devices(device)['name']}")
    else:
        print("기본 입력 디바이스 사용")
    
    print("녹음 중... (말씀해주세요)")
    
    try:
        # 녹음 시작
        recording = sd.rec(
            int(duration * sample_rate), 
            samplerate=sample_rate, 
            channels=channels,
            device=device,
            dtype='float64'
        )
        
        # 녹음 완료까지 대기
        sd.wait()
        
        print("녹음 완료!")
        return recording, sample_rate
        
    except Exception as e:
        print(f"녹음 오류: {e}")
        return None, None

def save_wav_file(audio_data, sample_rate, filename=None):
    """
    오디오 데이터를 WAV 파일로 저장
    
    Args:
        audio_data (numpy.ndarray): 오디오 데이터
        sample_rate (int): 샘플링 레이트
        filename (str): 저장할 파일명 (None이면 자동 생성)
    
    Returns:
        str: 저장된 파일 경로
    """
    if filename is None:
        # 현재 시간으로 파일명 생성
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.wav"
    
    # 오디오 데이터를 16비트 정수로 변환
    audio_int16 = np.int16(audio_data * 32767)
    
    # WAV 파일로 저장
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(1 if len(audio_int16.shape) == 1 else audio_int16.shape[1])
        wav_file.setsampwidth(2)  # 16비트 = 2바이트
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())
    
    file_size = os.path.getsize(filename)
    print(f"파일 저장 완료: {filename} ({file_size:,} bytes)")
    return filename

def play_recorded_audio(filename):
    """저장된 오디오 파일 재생"""
    try:
        # WAV 파일 읽기
        with wave.open(filename, 'rb') as wav_file:
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(-1)
            audio_data = np.frombuffer(frames, dtype=np.int16)
            
        print(f"\n=== 녹음 파일 재생: {filename} ===")
        print("재생 중...")
        
        # 오디오 재생
        sd.play(audio_data, sample_rate)
        sd.wait()
        print("재생 완료!")
        
    except Exception as e:
        print(f"재생 오류: {e}")

def main():
    """메인 함수"""
    print("🎤 마이크 녹음 테스트 프로그램")
    print("=" * 50)
    
    # 1. 오디오 디바이스 목록 출력
    try:
        list_audio_devices()
    except Exception as e:
        print(f"디바이스 목록 오류: {e}")
        return
    
    # 2. 사용자 입력
    try:
        device_input = input("사용할 디바이스 번호 (Enter=기본값): ").strip()
        device_id = int(device_input) if device_input else None
        
        duration_input = input("녹음 시간(초, Enter=5초): ").strip()
        duration = int(duration_input) if duration_input else 5
        
    except ValueError:
        print("잘못된 입력입니다. 기본값을 사용합니다.")
        device_id = None
        duration = 5
    
    # 3. 녹음 시작
    audio_data, sample_rate = record_audio(
        duration=duration, 
        device=device_id
    )
    
    if audio_data is None:
        print("녹음에 실패했습니다.")
        return
    
    # 4. 파일 저장
    filename = save_wav_file(audio_data, sample_rate)
    
    # 5. 녹음 결과 정보
    print(f"\n=== 녹음 정보 ===")
    print(f"파일명: {filename}")
    print(f"샘플링 레이트: {sample_rate} Hz")
    print(f"녹음 시간: {duration} 초")
    print(f"최대 음량: {np.max(np.abs(audio_data)):.3f}")
    print(f"평균 음량: {np.mean(np.abs(audio_data)):.3f}")
    
    # 6. 재생 옵션
    play_choice = input("\n녹음한 파일을 재생하시겠습니까? (y/N): ").strip().lower()
    if play_choice in ['y', 'yes']:
        play_recorded_audio(filename)
    
    print(f"\n✅ 프로그램 완료! 녹음 파일: {filename}")

if __name__ == "__main__":
    main()