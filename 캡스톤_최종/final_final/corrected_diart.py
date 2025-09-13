#!/usr/bin/env python3
"""
수정된 Diart 화자 분리 시스템
- 참고: https://gist.github.com/juanmc2005/ed6413e697e176cb36a149d8c40a3a5b
- 올바른 SlidingWindowFeature 처리 방식 적용
"""
import sys
import os
import time
import signal
import threading
from datetime import datetime
from pathlib import Path
import numpy as np
from typing import Optional, List, Dict, Tuple
import gc
import queue

# Audio processing
import torch
import soundfile as sf
import sounddevice as sd
from faster_whisper import WhisperModel

# Diart components
import diart.operators as dops
import rx.operators as ops
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import FileAudioSource, MicrophoneAudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow

# Rich for beautiful output
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

def concat(chunks, collar=0.05):
    """
    Diart 표준 concat 함수 (gist 참고)
    """
    if not chunks:
        return None, None
    
    first_annotation = chunks[0][0]
    first_waveform = chunks[0][1]
    
    annotation = Annotation(uri=first_annotation.uri)
    data = []
    
    for ann, wav in chunks:
        annotation.update(ann)
        data.append(wav.data)
    
    annotation = annotation.support(collar)
    
    window = SlidingWindow(
        first_waveform.sliding_window.duration,
        first_waveform.sliding_window.step,
        first_waveform.sliding_window.start,
    )
    
    data = np.concatenate(data, axis=0)
    return annotation, SlidingWindowFeature(data, window)

class OptimizedTranscriber:
    """최적화된 음성 인식기"""
    
    def __init__(self, model_size="small"):
        self.model_size = model_size
        self.console = Console()
        
        # 컨텍스트 관리
        self.context_buffer = ""
        self.max_context_length = 150
        
        # 중복 제거를 위한 최근 결과 저장
        self.recent_results = []
        self.max_recent_results = 10
        
        # 디바이스 설정
        if torch.cuda.is_available():
            self.device = "cuda"
            self.compute_type = "float16"
        else:
            self.device = "cpu"
            self.compute_type = "int8"
        
        self._load_model()
    
    def _load_model(self):
        """Whisper 모델 로드"""
        self.console.print(f"[yellow]🤖 Whisper {self.model_size} 로딩 중... ({self.device})[/yellow]")
        
        try:
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                num_workers=1
            )
            self.console.print("[green]✅ Whisper 로딩 완료![/green]")
            
        except Exception as e:
            self.console.print(f"[red]❌ Whisper 로딩 실패: {e}[/red]")
            raise
    
    def transcribe(self, waveform):
        """
        음성 인식 (waveform은 SlidingWindowFeature)
        """
        try:
            # SlidingWindowFeature에서 오디오 데이터 추출
            if hasattr(waveform, 'data'):
                audio_data = waveform.data.flatten().astype(np.float32)
            else:
                # 혹시 다른 형태라면
                audio_data = np.array(waveform).flatten().astype(np.float32)
            
            # 무음 체크
            if len(audio_data) == 0 or np.max(np.abs(audio_data)) < 0.005:
                return ""
            
            # 정규화
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data = audio_data * 0.9 / max_val
            
            # 컨텍스트 준비
            initial_prompt = self._get_context() if self.context_buffer else None
            
            # Whisper 실행
            segments, info = self.model.transcribe(
                audio_data,
                language="ko",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                beam_size=3,
                temperature=0.1,
                condition_on_previous_text=True,
                initial_prompt=initial_prompt,
                word_timestamps=False
            )
            
            # 텍스트 추출
            texts = []
            for segment in segments:
                text = segment.text.strip()
                if len(text) > 0 and segment.end - segment.start > 0.2:
                    texts.append(text)
            
            result = " ".join(texts).strip()
            
            # 중복 제거 처리
            if result:
                result = self._remove_duplicates(result)
                
                # 컨텍스트 업데이트
                if result:
                    self._update_context(result)
            
            return result
            
        except Exception as e:
            print(f"❌ 음성 인식 오류: {e}")
            return ""
    
    def identify_speakers(self, transcription, diarization, time_shift):
        """화자 식별"""
        text = transcription.strip() if isinstance(transcription, str) else ""
        if not text:
            return []
        
        # 화자 정보 추출
        speakers = diarization.labels()
        if not speakers:
            return [(0, text)]
        
        if len(speakers) == 1:
            speaker_id = int(list(speakers)[0].split("speaker")[1])
            return [(speaker_id, text)]
        
        # 가장 많이 말한 화자
        durations = {}
        for speaker in speakers:
            durations[speaker] = diarization.label_duration(speaker)
        
        dominant = max(durations, key=durations.get)
        speaker_id = int(dominant.split("speaker")[1])
        
        return [(speaker_id, text)]
    
    def _get_context(self):
        """컨텍스트 반환"""
        if len(self.context_buffer) <= self.max_context_length:
            return self.context_buffer
        
        context = self.context_buffer[-self.max_context_length:]
        space_idx = context.find(' ')
        if space_idx > 20:
            context = context[space_idx+1:]
        
        return context
    
    def _remove_duplicates(self, text):
        """중복 텍스트 제거"""
        if not text.strip():
            return ""
        
        # 최근 결과와 비교
        for recent_text in self.recent_results:
            # 완전히 같은 텍스트
            if text == recent_text:
                return ""
            
            # 90% 이상 유사한 텍스트 (Jaccard 유사도 사용)
            similarity = self._calculate_similarity(text, recent_text)
            if similarity > 0.9:
                return ""
            
            # 이전 텍스트에 포함되는 부분 텍스트
            if len(text) > 10 and text in recent_text:
                return ""
            
            # 이전 텍스트를 포함하는 확장된 텍스트 (중복 부분 제거)
            if len(recent_text) > 10 and recent_text in text:
                # 중복 부분을 제거하고 새로운 부분만 반환
                new_part = text.replace(recent_text, "").strip()
                if len(new_part) > 5:  # 최소 길이 체크
                    text = new_part
                else:
                    return ""
        
        # 최근 결과에 추가
        self.recent_results.append(text)
        if len(self.recent_results) > self.max_recent_results:
            self.recent_results.pop(0)
        
        return text
    
    def _calculate_similarity(self, text1, text2):
        """두 텍스트 간의 Jaccard 유사도 계산"""
        if not text1 or not text2:
            return 0.0
        
        # 단어 단위로 분할
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        # Jaccard 유사도 = 교집합 / 합집합
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _update_context(self, text):
        """컨텍스트 업데이트"""
        if self.context_buffer:
            self.context_buffer += " " + text
        else:
            self.context_buffer = text
        
        if len(self.context_buffer) > self.max_context_length * 2:
            self.context_buffer = self._get_context()
    
    def __call__(self, diarization, waveform):
        """메인 처리 함수"""
        transcription = self.transcribe(waveform)
        if not transcription:
            return []
        
        time_shift = waveform.sliding_window.start if hasattr(waveform, 'sliding_window') else 0
        return self.identify_speakers(transcription, diarization, time_shift)

class BeautifulTerminal:
    """터미널 출력 관리"""
    
    def __init__(self):
        self.console = Console()
        self.speaker_colors = {}
        self.current_text = []
        self.start_time = None
        
        self.colors = [
            "bright_red", "bright_green", "bright_blue", 
            "bright_magenta", "bright_cyan", "bright_yellow"
        ]
    
    def print_header(self, mode: str, model: str, speakers: Optional[int] = None):
        """헤더 출력"""
        self.console.clear()
        self.start_time = time.time()
        
        self.console.print("🎤 수정된 Diart 화자 분리 시스템", style="bold blue", justify="center")
        self.console.print("=" * 60, style="dim")
        self.console.print(f"📍 모드: [bold]{mode}[/bold]")
        self.console.print(f"🤖 모델: [bold]{model}[/bold]")
        self.console.print(f"👥 화자: [bold]{speakers or 'Auto'}[/bold]")
        self.console.print(f"⏰ 시작: [bold]{datetime.now().strftime('%H:%M:%S')}[/bold]")
        self.console.print("💡 종료: Ctrl+C", style="dim")
        self.console.print("=" * 60, style="dim")
        self.console.print()
    
    def add_text(self, speaker_id: int, text: str):
        """텍스트 추가"""
        if not text.strip():
            return
        
        # 화자 색상 할당
        if speaker_id not in self.speaker_colors:
            color_idx = len(self.speaker_colors) % len(self.colors)
            self.speaker_colors[speaker_id] = self.colors[color_idx]
        
        color = self.speaker_colors[speaker_id]
        
        # 화자 변경 시 새 줄
        if (self.current_text and 
            self.current_text[-1][0] != speaker_id):
            self.console.print()
        
        # 텍스트 출력
        self.console.print(text, style=color, end=" ")
        
        # 저장
        self.current_text.append((speaker_id, text))
    
    def print_footer(self):
        """푸터 출력"""
        duration = time.time() - self.start_time if self.start_time else 0
        
        self.console.print("\\n")
        self.console.print("=" * 60, style="dim")
        self.console.print("📊 처리 완료", style="bold green")
        self.console.print(f"⏱️  총 시간: {duration:.1f}초")
        self.console.print(f"👥 화자 수: {len(self.speaker_colors)}명")
        self.console.print(f"📝 세그먼트: {len(self.current_text)}개")
        self.console.print("=" * 60, style="dim")
    
    def get_plain_text(self) -> str:
        """순수 텍스트 반환"""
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
        
        return "\\n".join(result)

class CorrectedDiartProcessor:
    """수정된 Diart 프로세서"""
    
    def __init__(self):
        self.console = Console()
        self.terminal = BeautifulTerminal()
        
        # 모델들
        self.transcriber = None
        self.diarization = None
        self.source = None
        
        # 상태
        self.is_running = False
        self.stop_event = threading.Event()
        
        # 시그널 핸들러
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """종료 시그널 처리"""
        self.console.print("\\n[yellow]🛑 종료 신호 감지...[/yellow]")
        self.stop_processing()
    
    def get_user_config(self) -> Dict:
        """사용자 설정"""
        self.console.clear()
        self.console.print("🎤 수정된 Diart 설정", style="bold blue", justify="center")
        self.console.print("=" * 50, style="dim")
        
        # 모드 선택
        self.console.print("\\n📍 입력 모드:")
        self.console.print("  1. 파일 (data1.wav)")
        self.console.print("  2. 마이크 실시간")
        
        mode_choice = self.console.input("\\n선택 (1/2) [기본값: 1]: ").strip() or "1"
        
        # 모델 선택
        self.console.print("\\n🤖 Whisper 모델:")
        models = {
            "1": "tiny", "2": "base", "3": "small", 
            "4": "medium", "5": "large"
        }
        
        for k, v in models.items():
            self.console.print(f"  {k}. {v}")
        
        model_choice = self.console.input("\\n선택 (1-5) [기본값: 3]: ").strip() or "3"
        model_size = models.get(model_choice, "small")
        
        # 화자 수
        speakers_input = self.console.input("\\n👥 화자 수 [기본값: 자동]: ").strip()
        try:
            num_speakers = int(speakers_input) if speakers_input else None
        except ValueError:
            num_speakers = None
        
        # STT 청크 크기
        self.console.print("\\n⚙️ STT 청크 크기 (초):")
        self.console.print("   작은 값: 빠른 반응, 짧은 문장")
        self.console.print("   큰 값: 긴 문장, 높은 정확도")
        stt_chunk_input = self.console.input("STT 청크 크기 [기본값: 2.0]: ").strip()
        try:
            stt_chunk_size = float(stt_chunk_input) if stt_chunk_input else 2.0
            stt_chunk_size = max(1.0, min(10.0, stt_chunk_size))  # 1-10초 제한
        except ValueError:
            stt_chunk_size = 2.0
        
        return {
            "mode": "file" if mode_choice == "1" else "microphone",
            "model_size": model_size,
            "num_speakers": num_speakers,
            "stt_chunk_size": stt_chunk_size
        }
    
    def initialize_models(self, config: Dict) -> bool:
        """모델 초기화"""
        try:
            # Transcriber 초기화
            self.transcriber = OptimizedTranscriber(config["model_size"])
            
            # Diart 초기화 (화자 분리 정확도 향상을 위한 설정)
            if config["num_speakers"]:
                diarization_config = SpeakerDiarizationConfig(
                    duration=3,         # 5초 -> 3초로 줄여서 더 세밀한 분리
                    step=0.25,          # 0.5초 -> 0.25초로 줄여서 더 빠른 반응
                    latency="min",
                    tau_active=0.75,    # 0.8 -> 0.75로 살짝 낮춤
                    rho_update=0.1,     # 적절한 업데이트 속도 유지
                    delta_new=0.9,      # 0.95 -> 0.9로 살짝 낮춤 (새 화자 허용도 증가)
                    sample_rate=16000
                )
            else:
                diarization_config = SpeakerDiarizationConfig(
                    duration=3,
                    step=0.25,
                    latency="min",
                    tau_active=0.65,    # 자동 감지용으로 더 민감하게
                    rho_update=0.2,
                    delta_new=0.8,
                    sample_rate=16000
                )
            
            self.diarization = SpeakerDiarization(diarization_config)
            
            # GPU 가속
            if torch.cuda.is_available():
                try:
                    self.diarization.to(torch.device("cuda"))
                    self.console.print("[green]⚡ GPU 가속 활성화[/green]")
                except:
                    self.console.print("[yellow]⚠️ GPU 가속 실패, CPU 사용[/yellow]")
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 모델 초기화 실패: {e}[/red]")
            return False
    
    def on_transcription(self, transcription):
        """음성 인식 결과 처리"""
        if not transcription:
            return
        
        for speaker_id, text in transcription:
            if text.strip():
                self.terminal.add_text(speaker_id, text)
    
    def start_processing(self, config: Dict) -> bool:
        """처리 시작"""
        if not self.initialize_models(config):
            return False
        
        self.is_running = True
        
        try:
            # 헤더
            mode_name = "파일 처리" if config["mode"] == "file" else "실시간 마이크"
            self.terminal.print_header(mode_name, config["model_size"], config["num_speakers"])
            
            if config["mode"] == "file":
                return self._process_file(config)
            else:
                return self._process_microphone(config)
            
        except KeyboardInterrupt:
            self.console.print("\\n[yellow]사용자 중단[/yellow]")
            return True
        except Exception as e:
            self.console.print(f"\\n[red]❌ 처리 오류: {e}[/red]")
            return False
        finally:
            self.stop_processing()
    
    def _process_file(self, config: Dict) -> bool:
        """파일 처리 (Diart 스트림 방식)"""
        try:
            file_path = "data1.wav"
            if not os.path.exists(file_path):
                self.console.print(f"[red]❌ 파일 없음: {file_path}[/red]")
                return False
            
            # 파일 정보
            info = sf.info(file_path)
            self.console.print(f"[dim]📁 {file_path} ({info.duration:.1f}초, {info.samplerate}Hz)[/dim]")
            
            # 파일 소스 생성
            self.source = FileAudioSource(file_path, sample_rate=16000)
            
            # 처리 파이프라인 (gist 방식)
            transcription_duration = config["stt_chunk_size"]  # 사용자 설정값 사용
            batch_size = int(transcription_duration // 0.25)  # 0.25초 스텝에 맞춰 계산
            
            self.console.print(f"[dim]⚙️ STT 청크: {transcription_duration}초, 배치 크기: {batch_size}[/dim]")
            
            stream = self.source.stream.pipe(
                # 오디오 스트림을 슬라이딩 윈도우로 재배열 (화자 분리용)
                dops.rearrange_audio_stream(3, 0.25, 16000),
                # 배치로 묶기
                ops.buffer_with_count(count=batch_size),
                # 화자 분리
                ops.map(self.diarization),
                # 청크 결합
                ops.map(concat),
                # 유효한 결과만 필터
                ops.filter(lambda ann_wav: ann_wav and ann_wav[0] and ann_wav[0].get_timeline().duration() > 0),
                # 음성 인식
                ops.starmap(self.transcriber),
                # 빈 결과 필터
                ops.filter(lambda x: x),
                # 결과 처리
                ops.map(self.on_transcription),
            ).subscribe(
                on_next=lambda x: None,
                on_error=lambda e: self.console.print(f"[red]❌ 파이프라인 오류: {e}[/red]"),
                on_completed=lambda: self.stop_processing()
            )
            
            # 파일 읽기 시작
            self.source.read()
            
            # 처리 완료까지 대기
            while self.is_running:
                time.sleep(0.1)
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ 파일 처리 오류: {e}[/red]")
            return False
    
    def _select_microphone(self) -> Optional[int]:
        """마이크 장치 선택"""
        try:
            # 사용 가능한 오디오 장치 목록
            devices = sd.query_devices()
            input_devices = []
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    input_devices.append((i, device))
            
            if not input_devices:
                self.console.print("[red]❌ 입력 장치를 찾을 수 없습니다[/red]")
                return None
            
            # 장치 목록 출력
            self.console.print("\n🎤 사용 가능한 마이크 장치:")
            self.console.print("  0. 기본 장치")
            
            for idx, (device_id, device) in enumerate(input_devices):
                channels = device['max_input_channels']
                sample_rate = int(device['default_samplerate'])
                self.console.print(f"  {idx+1}. {device['name']} ({channels}ch, {sample_rate}Hz)")
            
            # 사용자 선택
            while True:
                try:
                    choice = self.console.input(f"\n선택 (0-{len(input_devices)}) [기본값: 0]: ").strip()
                    if not choice:
                        choice = "0"
                    
                    choice_idx = int(choice)
                    if choice_idx == 0:
                        return None  # 기본 장치
                    elif 1 <= choice_idx <= len(input_devices):
                        device_id, device = input_devices[choice_idx - 1]
                        self.console.print(f"[green]✅ 선택됨: {device['name']}[/green]")
                        return device_id
                    else:
                        self.console.print("[red]❌ 잘못된 선택입니다[/red]")
                        
                except (ValueError, EOFError, KeyboardInterrupt):
                    self.console.print("[yellow]기본 장치를 사용합니다[/yellow]")
                    return None
            
        except Exception as e:
            self.console.print(f"[red]❌ 장치 선택 오류: {e}[/red]")
            return None
    
    def _test_microphone(self, device_id: Optional[int]) -> bool:
        """마이크 테스트"""
        try:
            self.console.print("\n🔊 마이크 테스트 (3초간 말해보세요)...")
            
            # 3초간 녹음
            duration = 3
            sample_rate = 16000
            
            recording = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype=np.float32,
                device=device_id
            )
            
            # 실시간 레벨 표시
            for i in range(duration):
                time.sleep(1)
                self.console.print(f"[dim]{'.' * (i+1)}[/dim]", end="")
            
            sd.wait()  # 녹음 완료 대기
            
            # 볼륨 레벨 체크
            max_level = np.max(np.abs(recording))
            rms_level = np.sqrt(np.mean(recording ** 2))
            
            self.console.print(f"\n📊 테스트 결과:")
            self.console.print(f"   최대 볼륨: {max_level:.3f}")
            self.console.print(f"   평균 볼륨: {rms_level:.3f}")
            
            if max_level < 0.01:
                self.console.print("[red]❌ 볼륨이 너무 낮습니다. 마이크를 확인하세요[/red]")
                return False
            elif max_level > 0.95:
                self.console.print("[yellow]⚠️ 볼륨이 너무 큽니다. 입력 레벨을 낮추세요[/yellow]")
                return True
            else:
                self.console.print("[green]✅ 마이크가 정상적으로 작동합니다[/green]")
                return True
                
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 테스트 실패: {e}[/red]")
            return False

    def _process_microphone(self, config: Dict) -> bool:
        """마이크 실시간 처리 (sounddevice 기반)"""
        try:
            # 마이크 장치 선택
            mic_device = self._select_microphone()
            
            # 마이크 테스트 옵션
            test_choice = self.console.input("\n🔧 마이크 테스트를 하시겠습니까? (Y/n): ").strip().lower()
            if test_choice not in ['n', 'no', 'ㄴ']:
                if not self._test_microphone(mic_device):
                    retry = self.console.input("계속 진행하시겠습니까? (y/N): ").strip().lower()
                    if retry not in ['y', 'yes', 'ㅇ']:
                        return False
            
            self.console.print(f"[green]🎤 마이크 준비 완료! (장치: {mic_device or '기본'})[/green]")
            self.console.print("[dim]💡 실시간 음성 인식이 시작됩니다...[/dim]")
            
            # STT 설정
            transcription_duration = config["stt_chunk_size"]
            self.console.print(f"[dim]⚙️ STT 청크: {transcription_duration}초[/dim]")
            
            # sounddevice 기반 실시간 처리
            return self._sounddevice_microphone_processing(mic_device, transcription_duration)
            
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 처리 오류: {e}[/red]")
            return False
    
    def _sounddevice_microphone_processing(self, device_id: Optional[int], chunk_duration: float) -> bool:
        """sounddevice를 사용한 마이크 처리 - Diart 스트림 방식 사용"""
        try:
            # MicrophoneAudioSource 사용 (파일 처리와 동일한 구조)

            config = SpeakerDiarizationConfig(
                duration=5,
                step=0.5,
                latency="min",
                tau_active=0.5,
                rho_update=0.1,
                delta_new=0.57
            )
            dia = SpeakerDiarization(config)
            self.source = MicrophoneAudioSource(16000, device=device_id)
            
            # 처리 파이프라인 (파일 처리와 동일)
            transcription_duration = chunk_duration
            batch_size = int(transcription_duration // 0.25)  # 0.25초 스텝에 맞춰 계산
            
            self.console.print(f"[dim]⚙️ STT 청크: {transcription_duration}초, 배치 크기: {batch_size}[/dim]")
            
            stream = self.source.stream.pipe(
                # 오디오 스트림을 슬라이딩 윈도우로 재배열 (화자 분리용)
                dops.rearrange_audio_stream(3, 0.25, 16000),
                # 배치로 묶기
                ops.buffer_with_count(count=batch_size),
                # 화자 분리
                ops.map(self.diarization),
                # 청크 결합
                ops.map(concat),
                # 유효한 결과만 필터
                ops.filter(lambda ann_wav: ann_wav and ann_wav[0] and ann_wav[0].get_timeline().duration() > 0),
                # 음성 인식
                ops.starmap(self.transcriber),
                # 빈 결과 필터
                ops.filter(lambda x: x),
                # 결과 처리
                ops.map(self.on_transcription),
            ).subscribe(
                on_next=lambda x: None,
                on_error=lambda e: self.console.print(f"[red]❌ 파이프라인 오류: {e}[/red]"),
                on_completed=lambda: self.stop_processing()
            )
            
            # 스트림 시작
            self.console.print("\n[green]🟢 실시간 처리 시작[/green]")
            self.console.print("[dim]말하세요...[/dim]\n")
            
            # 마이크 읽기 시작
            self.source.read()
            
            # 처리 완료까지 대기
            while self.is_running:
                time.sleep(0.1)
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ sounddevice 처리 오류: {e}[/red]")
            return False
    
    
    def stop_processing(self):
        """처리 중단"""
        self.is_running = False
        self.stop_event.set()
        
        if self.source:
            try:
                self.source.close()
            except Exception:
                pass
        
        gc.collect()
    
    def save_results(self) -> Optional[str]:
        """결과 저장"""
        text_content = self.terminal.get_plain_text()
        if not text_content:
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"corrected_diart_result_{timestamp}.txt"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\\n")
                f.write("수정된 Diart 화자 분리 결과\\n")
                f.write(f"생성 시간: {datetime.now()}\\n")
                f.write("=" * 50 + "\\n\\n")
                f.write(text_content)
                f.write("\\n\\n" + "=" * 50)
            
            return filename
            
        except Exception as e:
            self.console.print(f"[red]❌ 저장 실패: {e}[/red]")
            return None

def main():
    """메인 함수"""
    processor = CorrectedDiartProcessor()
    
    try:
        # 설정
        config = processor.get_user_config()
        
        # 처리
        success = processor.start_processing(config)
        
        if success:
            # 결과
            processor.terminal.print_footer()
            
            # 저장
            if processor.console.input("\\n💾 결과 저장? (y/N): ").strip().lower() in ['y', 'yes']:
                filename = processor.save_results()
                if filename:
                    processor.console.print(f"[green]✅ 저장됨: {filename}[/green]")
            
            processor.console.print("\\n[bold green]🎉 처리 완료![/bold green]")
        else:
            processor.console.print("\\n[red]❌ 처리 실패[/red]")
            
    except KeyboardInterrupt:
        processor.console.print("\\n[yellow]👋 종료[/yellow]")
    except Exception as e:
        processor.console.print(f"\\n[red]❌ 오류: {e}[/red]")

if __name__ == "__main__":
    main()