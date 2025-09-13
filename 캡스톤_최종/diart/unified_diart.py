#!/usr/bin/env python3
"""
통합 Diart 화자 분리 시스템
- 파일/마이크 입력 지원
- 실시간 STT + 화자 분리
- 예쁜 터미널 UI
- 줄글 형태 출력
"""
import sys
import os
import time
import signal
import threading
from datetime import datetime
from pathlib import Path
import numpy as np
from typing import Optional, List, Dict
import queue
import gc

# Audio processing
import torch
import sounddevice as sd
import soundfile as sf

# Local utilities
from microphone_utils import list_microphones, select_microphone, test_microphone
from redis_communication import RedisCommunicationManager, MessageType

# Diart components
import diart.operators as dops
import rx.operators as ops
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import FileAudioSource, MicrophoneAudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow

# Optimization
from functools import lru_cache
from memory_optimizer import MemoryOptimizedContext

class UnifiedTranscriber:
    """통합 음성 인식기 (파일/마이크 공용)"""
    
    def __init__(self, model_size="small"):
        self.model_size = model_size
        self._counter = 0
        
        # Whisper 초기화
        try:
            from faster_whisper import WhisperModel
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            
            print(f"🤖 Whisper 모델 로딩 중... ({model_size} on {device})")
            self.whisper_model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                num_workers=1
            )
            self.use_whisper = True
            print("✅ Whisper 모델 로드 완료")
            
        except Exception as e:
            print(f"⚠️ Whisper 로드 실패, Mock 사용: {e}")
            self.use_whisper = False
            self._mock_texts = [
                "안녕하세요 오늘 회의를 시작하겠습니다",
                "네 좀 더 자세히 설명해 주세요",
                "이 부분에 대해서는 어떻게 생각하시나요",
                "좋은 아이디어네요 그렇게 진행합시다",
                "다음 안건으로 넘어가겠습니다",
                "오늘 논의는 여기까지 하겠습니다"
            ]
    
    def transcribe(self, waveform) -> str:
        """음성을 텍스트로 변환 (디버그 버전)"""
        if not self.use_whisper:
            self._counter += 1
            result = self._mock_texts[self._counter % len(self._mock_texts)]
            print(f"[DEBUG] Mock 음성인식: {result}")
            return result
        
        try:
            # 오디오 전처리
            audio_data = waveform.data.flatten().astype(np.float32)
            print(f"[DEBUG] 오디오 데이터: {audio_data.shape}, 범위: [{np.min(audio_data):.4f}, {np.max(audio_data):.4f}]")
            
            # 무음 구간 건너뛰기
            rms = np.sqrt(np.mean(audio_data ** 2))
            print(f"[DEBUG] RMS 에너지: {rms:.6f}")
            if rms < 0.001:
                print(f"[DEBUG] 무음 구간으로 판단 (RMS: {rms:.6f})")
                return ""
            
            # 정규화
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data *= 0.9 / max_val
                print(f"[DEBUG] 오디오 정규화 완료 (max: {max_val:.4f})")
            
            print(f"[DEBUG] Whisper 음성인식 시작...")
            
            # 간단한 설정으로 시작
            segments, info = self.whisper_model.transcribe(
                audio_data,
                language="ko",
                vad_filter=False,  # VAD 비활성화로 시작
                word_timestamps=False,
                beam_size=1,       # 가장 빠른 설정
                temperature=0.0
            )
            
            print(f"[DEBUG] Whisper 완료, 세그먼트 수: {len(list(segments))}")
            
            # 다시 세그먼트 만들기 (이터레이터가 소비됨)
            segments, _ = self.whisper_model.transcribe(
                audio_data,
                language="ko",
                vad_filter=False,
                word_timestamps=False,
                beam_size=1,
                temperature=0.0
            )
            
            # 텍스트 추출
            texts = []
            segment_count = 0
            for s in segments:
                segment_count += 1
                duration = s.end - s.start
                text = s.text.strip()
                print(f"[DEBUG] 세그먼트 {segment_count}: {duration:.2f}초, '{text}'")
                
                if duration > 0.05 and len(text) > 0:  # 매우 관대한 조건
                    texts.append(text)
            
            result = " ".join(texts).strip()
            print(f"[DEBUG] 최종 텍스트: '{result}'")
            return result
            
        except Exception as e:
            print(f"[DEBUG] Whisper 오류: {e}")
            import traceback
            traceback.print_exc()
            return ""
    
    @lru_cache(maxsize=64)
    def _extract_speaker_id(self, speaker_label: str) -> int:
        """화자 ID 추출 (캐시됨)"""
        return int(speaker_label.split("speaker")[1])
    
    def identify_speaker(self, diarization) -> int:
        """화자 식별 (개선된 버전)"""
        speakers = diarization.labels()
        if not speakers:
            return 0
        
        if len(speakers) == 1:
            return self._extract_speaker_id(speakers[0])
        
        # 가장 많이 말한 화자 선택 (안정성 향상)
        speaker_durations = {}
        for spk in speakers:
            duration = diarization.label_duration(spk)
            # 최소 임계값 적용
            if duration > 0.1:  # 0.1초 이상만 고려
                speaker_durations[spk] = duration
        
        if not speaker_durations:
            return 0
        
        dominant = max(speaker_durations, key=speaker_durations.get)
        return self._extract_speaker_id(dominant)
    
    def __call__(self, diarization, waveform):
        """전체 처리 파이프라인"""
        text = self.transcribe(waveform)
        
        if not text:
            return []
        
        speaker_id = self.identify_speaker(diarization)
        return [(speaker_id, text)]

class BeautifulTerminal:
    """예쁜 터미널 출력 관리자"""
    
    def __init__(self):
        self.colors = {
            0: '\033[91m',  # 빨강
            1: '\033[92m',  # 초록
            2: '\033[94m',  # 파랑
            3: '\033[95m',  # 마젠타
            4: '\033[96m',  # 시안
            5: '\033[93m',  # 노랑
        }
        self.reset = '\033[0m'
        self.bold = '\033[1m'
        self.dim = '\033[2m'
        
        # 상태 정보
        self.speaker_names = {}
        self.current_text = []
        self.start_time = None
        
    def clear_screen(self):
        """화면 지우기"""
        os.system('clear' if os.name == 'posix' else 'cls')
    
    def get_speaker_color(self, speaker_id: int) -> str:
        """화자별 색상 반환"""
        return self.colors.get(speaker_id % len(self.colors), self.reset)
    
    def get_speaker_name(self, speaker_id: int) -> str:
        """화자 이름 반환"""
        if speaker_id == -1 or speaker_id not in self.speaker_names:
            if speaker_id == -1:
                return "미지의 화자"
            self.speaker_names[speaker_id] = f"화자{speaker_id + 1}"
        return self.speaker_names[speaker_id]
    
    def print_header(self, mode: str, model: str, speakers: Optional[int] = None):
        """헤더 출력"""
        self.clear_screen()
        self.start_time = time.time()
        
        print(f"{self.bold}{'='*60}{self.reset}")
        print(f"{self.bold}🎤 통합 Diart 화자 분리 시스템{self.reset}")
        print(f"{self.bold}{'='*60}{self.reset}")
        print(f"📍 입력 모드: {self.bold}{mode}{self.reset}")
        print(f"🤖 Whisper 모델: {self.bold}{model}{self.reset}")
        print(f"👥 화자 수: {self.bold}{speakers or 'Auto'}{self.reset}")
        print(f"⏰ 시작 시간: {self.bold}{datetime.now().strftime('%H:%M:%S')}{self.reset}")
        print(f"{self.dim}💡 종료하려면 Ctrl+C 를 누르세요{self.reset}")
        print(f"{'='*60}")
        print()
    
    def add_text(self, speaker_id: int, text: str):
        """텍스트 추가 (개선된 버전)"""
        if not text.strip():
            return
        
        color = self.get_speaker_color(speaker_id)
        speaker_name = self.get_speaker_name(speaker_id)
        
        # 새로운 화자인 경우 줄바꿈 및 화자 표시
        if not self.current_text or self.current_text[-1][0] != speaker_id:
            if self.current_text:  # 첫 번째가 아니면
                print()  # 이전 화자 끝
            print(f"\n{color}[{speaker_name}]{self.reset}: ", end="")
        
        # 텍스트 출력 (색상 없이)
        print(text, end=" ", flush=True)
        
        # 내부 저장용
        self.current_text.append((speaker_id, text))
    
    def get_plain_text(self) -> str:
        """색상 없는 순수 텍스트 반환"""
        if not self.current_text:
            return ""
        
        result = []
        current_speaker = None
        current_line = []
        
        for speaker_id, text in self.current_text:
            if current_speaker != speaker_id:
                if current_line:
                    result.append(" ".join(current_line))
                    current_line = []
                current_speaker = speaker_id
            
            current_line.append(text)
        
        if current_line:
            result.append(" ".join(current_line))
        
        return "\n".join(result)
    
    def print_footer(self):
        """푸터 출력"""
        if self.start_time:
            duration = time.time() - self.start_time
            print(f"\n\n{self.dim}{'='*60}{self.reset}")
            print(f"{self.bold}📊 처리 완료{self.reset}")
            print(f"⏱️  총 시간: {duration:.1f}초")
            print(f"👥 발견된 화자: {len(self.speaker_names)}명")
            print(f"📝 텍스트 세그먼트: {len(self.current_text)}개")
            print(f"{self.dim}{'='*60}{self.reset}")

class UnifiedDiartProcessor:
    """통합 Diart 프로세서"""
    
    def __init__(self, use_redis=True):
        self.terminal = BeautifulTerminal()
        self.transcriber = None
        self.diarization = None
        self.source = None
        self.is_running = False
        self.stop_event = threading.Event()
        
        # Redis 통신 매니저 초기화
        self.use_redis = use_redis
        self.redis_manager = None
        if use_redis:
            try:
                self.redis_manager = RedisCommunicationManager()
                if self.redis_manager.ping():
                    print("✅ Redis 연결 성공")
                else:
                    print("⚠️ Redis 서버에 연결할 수 없습니다. Redis 없이 실행합니다.")
                    self.use_redis = False
            except Exception as e:
                print(f"⚠️ Redis 초기화 실패: {e}. Redis 없이 실행합니다.")
                self.use_redis = False
        
        # 시그널 핸들러 등록
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """종료 시그널 핸들러"""
        print(f"\n{self.terminal.bold}🛑 종료 시그널 감지...{self.terminal.reset}")
        self.stop_processing()
    
    def get_user_config(self) -> Dict:
        """사용자 설정 입력받기"""
        self.terminal.clear_screen()
        print(f"{self.terminal.bold}🎤 통합 Diart 화자 분리 시스템{self.terminal.reset}")
        print(f"{'='*50}")
        print()
        
        # 1. 입력 모드 선택
        print("📍 입력 모드를 선택하세요:")
        print("  1. 파일 입력 (data1.wav)")
        print("  2. 마이크 실시간 입력")
        print()
        
        while True:
            try:
                mode_choice = input("선택 (1/2, 기본값=1): ").strip() or "1"
                if mode_choice in ["1", "2"]:
                    break
                print("❌ 1 또는 2를 입력하세요.")
            except (EOFError, KeyboardInterrupt):
                mode_choice = "1"
                break
        
        # 마이크 모드 선택 시 장치 설정
        mic_device = None
        if mode_choice == "2":
            print("\n🎤 마이크 설정을 진행합니다...")
            mic_device = select_microphone()
            
            # 마이크 테스트
            test_choice = input("\n마이크 테스트를 하시겠습니까? (Y/n): ").strip().lower()
            if test_choice not in ['n', 'no', 'ㄴ']:
                test_microphone(mic_device)
        
        # 2. Whisper 모델 크기 선택
        print("\n🤖 Whisper 모델 크기를 선택하세요:")
        print("  1. tiny    (가장 빠름, 정확도 낮음)")
        print("  2. base    (빠름, 보통 정확도)")
        print("  3. small   (균형잡힌 선택) [추천]")
        print("  4. medium  (느림, 높은 정확도)")
        print("  5. large   (가장 느림, 최고 정확도)")
        print()
        
        model_map = {"1": "tiny", "2": "base", "3": "small", "4": "medium", "5": "large"}
        while True:
            try:
                model_choice = input("선택 (1-5, 기본값=3): ").strip() or "3"
                if model_choice in model_map:
                    break
                print("❌ 1-5 사이의 숫자를 입력하세요.")
            except (EOFError, KeyboardInterrupt):
                model_choice = "3"
                break
        
        # 3. 화자 수 설정
        print("\n👥 화자 수를 설정하세요:")
        print("   (비워두면 자동 감지)")
        print()
        
        try:
            speakers_input = input("화자 수 (기본값=자동): ").strip()
            num_speakers = int(speakers_input) if speakers_input else None
            if num_speakers and num_speakers < 1:
                print("⚠️ 잘못된 화자 수, 자동 감지로 설정")
                num_speakers = None
        except (ValueError, EOFError, KeyboardInterrupt):
            num_speakers = None
        
        return {
            "mode": "file" if mode_choice == "1" else "microphone",
            "model": model_map[model_choice],
            "num_speakers": num_speakers,
            "mic_device": mic_device
        }
    
    def initialize_models(self, config: Dict) -> bool:
        """모델 초기화"""
        try:
            # 음성 인식기 초기화
            self.transcriber = UnifiedTranscriber(config["model"])
            
            # 화자 분리 모델 초기화 (보수적 설정으로 복원)
            print(f"[DEBUG] 화자 분리 초기화 중... (화자 수: {config['num_speakers']})")
            
            if config["num_speakers"]:
                # 화자 수가 지정된 경우 - 보수적 설정
                diarization_config = SpeakerDiarizationConfig(
                    duration=5,
                    step=0.5,
                    latency="min",
                    tau_active=0.7,     # 다시 높여서 안정성 확보
                    rho_update=0.1,     # 낮춰서 안정성 확보
                    delta_new=0.8,      # 높여서 새 화자 생성 제한
                    sample_rate=16000
                )
            else:
                # 자동 감지용 설정
                diarization_config = SpeakerDiarizationConfig(
                    duration=5,
                    step=0.5,
                    latency="min",
                    tau_active=0.6,
                    rho_update=0.2,
                    delta_new=0.7,
                    sample_rate=16000
                )
            
            self.diarization = SpeakerDiarization(diarization_config)
            
            # GPU 가속
            if torch.cuda.is_available():
                try:
                    self.diarization.to(torch.device("cuda"))
                    print("⚡ GPU 가속 활성화")
                except Exception:
                    print("⚠️ GPU 가속 실패, CPU 사용")
            
            # 오디오 소스 초기화
            if config["mode"] == "file":
                file_path = "data1.wav"
                if not os.path.exists(file_path):
                    print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
                    return False
                
                # 파일 정보 확인
                import soundfile as sf
                info = sf.info(file_path)
                print(f"[DEBUG] 파일 정보: {info.samplerate}Hz, {info.duration:.1f}초, {info.channels}채널")
                
                # 샘플링 레이트를 원본 파일에 맞춰 조정
                target_samplerate = 16000  # diart는 16kHz를 선호
                self.source = FileAudioSource(file_path, sample_rate=target_samplerate)
                print(f"📁 파일 로드: {file_path} ({info.samplerate}Hz -> {target_samplerate}Hz)")
            else:
                mic_device_info = config.get("mic_device")
                target_samplerate = 16000
                
                # 마이크 장치 정보에서 device ID 추출
                if mic_device_info:
                    device_id = mic_device_info['id']
                    device_name = f"장치 {device_id} ({mic_device_info['name']})"
                else:
                    device_id = None
                    device_name = "기본 장치"
                
                self.source = MicrophoneAudioSource(target_samplerate, device=device_id)
                print(f"🎤 마이크 준비 완료 ({device_name}, {target_samplerate}Hz)")
            
            return True
            
        except Exception as e:
            print(f"❌ 초기화 실패: {e}")
            return False
    
    def _concat_optimized(self, chunks):
        """밸런스 잡힌 chunk 결합"""
        if not chunks:
            return None, None
        
        first_annotation = chunks[0][0]
        first_waveform = chunks[0][1]
        annotation = Annotation(uri=first_annotation.uri)
        
        # 모든 annotation 합치기
        for ann, _ in chunks:
            annotation.update(ann)
        
        # collar 값을 늘려 연속성 향상
        annotation = annotation.support(0.1)  # 0.05 -> 0.1로 증가
        return annotation, first_waveform
    
    def _on_transcription(self, result):
        """음성 인식 결과 처리"""
        if not result:
            return
        
        for speaker_id, text in result:
            if text.strip():
                self.terminal.add_text(speaker_id, text)
                
                # Redis로 STT 결과 전송
                if self.use_redis and self.redis_manager:
                    try:
                        transcription_data = {
                            'speaker_id': speaker_id,
                            'text': text,
                            'timestamp': time.time()
                        }
                        
                        self.redis_manager.send_message(
                            queue="transcription",
                            msg_type=MessageType.TRANSCRIPTION,
                            data=transcription_data,
                            sender="diart_processor"
                        )
                    except Exception as e:
                        print(f"⚠️ Redis 전송 실패: {e}")
    
    def start_processing(self, config: Dict) -> bool:
        """처리 시작"""
        if not self.initialize_models(config):
            return False
        
        with MemoryOptimizedContext(auto_optimize=True):
            self.is_running = True
            
            try:
                # 헤더 출력
                mode_name = "파일 처리" if config["mode"] == "file" else "실시간 마이크"
                self.terminal.print_header(mode_name, config["model"], config["num_speakers"])
                
                # Redis로 회의 시작 메시지 전송
                if self.use_redis and self.redis_manager:
                    try:
                        start_data = {
                            'mode': config["mode"],
                            'model': config["model"],
                            'num_speakers': config["num_speakers"],
                            'topic': config.get("meeting_topic", "회의 주제"),
                            'timestamp': time.time()
                        }
                        
                        self.redis_manager.send_message(
                            queue="transcription",
                            msg_type=MessageType.START,
                            data=start_data,
                            sender="diart_processor"
                        )
                        print("✅ 회의 시작 메시지 전송")
                    except Exception as e:
                        print(f"⚠️ Redis 시작 메시지 전송 실패: {e}")
                
                # 처리 파이프라인 설정 (디버그 버전)
                batch_size = 4
                
                print("[DEBUG] 파이프라인 시작")
                
                def debug_step(name):
                    def wrapper(x):
                        print(f"[DEBUG] {name}: {type(x)} - {x}")
                        return x
                    return wrapper
                
                # 샘플링 레이트 맞춤
                target_samplerate = 16000
                
                # 디버그 제거 및 안정성 개선
                stream = self.source.stream.pipe(
                    dops.rearrange_audio_stream(5, 0.5, target_samplerate),
                    ops.buffer_with_count(count=batch_size),
                    ops.map(self.diarization),
                    ops.map(self._concat_optimized),
                    ops.filter(lambda ann_wav: ann_wav and ann_wav[0] and ann_wav[0].get_timeline().duration() > 0),
                    ops.starmap(self.transcriber),
                    ops.filter(lambda x: x),
                    ops.map(self._on_transcription),
                ).subscribe(
                    on_next=lambda x: None,
                    on_error=lambda e: print(f"\n❌ 오류: {e}"),
                    on_completed=lambda: self.stop_processing()
                )
                
                # 파일 처리 시작 또는 마이크 대기
                if config["mode"] == "file":
                    self.source.read()
                
                # 메인 루프
                while self.is_running and not self.stop_event.is_set():
                    time.sleep(0.1)
                
            except KeyboardInterrupt:
                pass
            except Exception as e:
                print(f"\n❌ 처리 중 오류: {e}")
            finally:
                self.stop_processing()
        
        return True
    
    def stop_processing(self):
        """처리 중단"""
        self.is_running = False
        self.stop_event.set()
        
        # Redis로 회의 종료 메시지 전송
        if self.use_redis and self.redis_manager:
            try:
                stop_data = {
                    'total_speakers': len(self.terminal.speaker_names) if self.terminal else 0,
                    'timestamp': time.time()
                }
                
                self.redis_manager.send_message(
                    queue="transcription",
                    msg_type=MessageType.STOP,
                    data=stop_data,
                    sender="diart_processor"
                )
                print("✅ 회의 종료 메시지 전송")
            except Exception as e:
                print(f"⚠️ Redis 종료 메시지 전송 실패: {e}")
        
        if self.source:
            try:
                self.source.close()
            except Exception:
                pass
        
        # 캐시 정리
        if self.transcriber and hasattr(self.transcriber, '_extract_speaker_id'):
            self.transcriber._extract_speaker_id.cache_clear()
        
        # Redis 연결 정리
        if self.redis_manager:
            try:
                self.redis_manager.close()
            except Exception:
                pass
        
        gc.collect()
    
    def save_results(self) -> str:
        """결과 저장"""
        text_content = self.terminal.get_plain_text()
        if not text_content:
            return ""
        
        # 파일명 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"diart_result_{timestamp}.txt"
        filepath = Path(filename)
        
        try:
            # 파일 저장
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\n")
                f.write("Diart 화자 분리 결과\n")
                f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 50 + "\n\n")
                f.write(text_content)
                f.write("\n\n" + "=" * 50 + "\n")
                f.write("처리 완료\n")
            
            return str(filepath)
            
        except Exception as e:
            print(f"❌ 파일 저장 실패: {e}")
            return ""

def main():
    """메인 함수"""
    import argparse
    
    # 명령줄 인자 파싱
    parser = argparse.ArgumentParser(description='Unified Diart 화자 분리 시스템')
    parser.add_argument('--source', choices=['file', 'microphone'], default=None,
                       help='입력 소스 (file 또는 microphone)')
    parser.add_argument('--model', choices=['tiny', 'base', 'small', 'medium', 'large'], 
                       default='small', help='Whisper 모델 크기')
    parser.add_argument('--speakers', type=int, default=None,
                       help='화자 수 (자동 감지는 None)')
    parser.add_argument('--output-format', choices=['terminal', 'redis'], default='terminal',
                       help='출력 형식')
    parser.add_argument('--meeting-topic', type=str, default='회의 주제',
                       help='회의 주제')
    
    args = parser.parse_args()
    
    processor = UnifiedDiartProcessor()
    
    try:
        # 명령줄 인자가 있으면 사용, 없으면 대화형 모드
        if args.source:
            # 자동 설정 모드
            config = {
                "mode": args.source,
                "model": args.model,
                "num_speakers": args.speakers,
                "mic_device": None,  # 기본 마이크 사용
                "meeting_topic": args.meeting_topic
            }
            
            if args.source == "microphone":
                print("🎤 마이크 모드로 시작합니다...")
                print(f"📊 설정: 모델={args.model}, 화자수={args.speakers or '자동'}")
                
                # 기본 마이크 사용
                from microphone_utils import list_microphones
                mics = list_microphones()
                if mics:
                    # 첫 번째 마이크 자동 선택
                    config["mic_device"] = mics[0]
                    print(f"🎤 자동 선택된 마이크: {mics[0]['name']}")
        else:
            # 대화형 모드
            config = processor.get_user_config()
        
        # 처리 시작
        success = processor.start_processing(config)
        
        if success:
            # 결과 출력
            processor.terminal.print_footer()
            
            # 파일 저장
            print(f"\n💾 결과를 저장하시겠습니까? (y/N): ", end="")
            try:
                save_choice = input().strip().lower()
                if save_choice in ['y', 'yes', 'ㅇ']:
                    filepath = processor.save_results()
                    if filepath:
                        print(f"✅ 결과가 저장되었습니다: {filepath}")
                    else:
                        print("❌ 저장할 내용이 없습니다.")
            except (EOFError, KeyboardInterrupt):
                pass
            
            print(f"\n{processor.terminal.bold}🎉 처리가 완료되었습니다!{processor.terminal.reset}")
        else:
            print("❌ 처리 실패")
            
    except KeyboardInterrupt:
        print(f"\n{processor.terminal.bold}👋 프로그램을 종료합니다.{processor.terminal.reset}")
    except Exception as e:
        print(f"❌ 예상치 못한 오류: {e}")

if __name__ == "__main__":
    main()