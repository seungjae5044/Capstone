#!/usr/bin/env python3
"""
🎤 Premium Diart 화자 분리 프로세서
- 아름다운 Terminal UI (Rich 라이브러리)
- 안정적인 마이크 입력 처리
- Redis 통신 통합
- 실시간 STT + 화자 분리
- 강력한 에러 처리 및 복구
"""

import argparse
import asyncio
import signal
import sys
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import traceback

# Fix OpenMP and BrokenPipeError issues
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'


from fix_broken_pipe import init_safe_io
init_safe_io()


# Audio & ML libraries
import torch
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Diart components
import diart.operators as dops
import rx.operators as ops
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import FileAudioSource, MicrophoneAudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow

# Rich UI components
from rich.console import Console
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from rich.align import Align
from rich.columns import Columns

# Local imports
from redis_communication import RedisCommunicationManager, MessageType
from microphone_utils import list_microphones

class PremiumUI:
    """Premium Terminal UI Manager"""
    
    def __init__(self):
        self.console = Console()
        self.layout = Layout()
        self.live = None
        
        # UI State
        self.status = "초기화 중..."
        self.meeting_topic = "회의 주제 설정 대기"
        self.current_speaker = None
        self.last_transcription = ""
        self.transcription_history = []
        self.speaker_stats = {}
        self.start_time = None
        self.model_info = {}
        self.redis_status = "연결 대기"
        
        # Colors for speakers
        self.speaker_colors = {
            "SPEAKER_00": "bright_red",
            "SPEAKER_01": "bright_green", 
            "SPEAKER_02": "bright_blue",
            "SPEAKER_03": "bright_magenta",
            "SPEAKER_04": "bright_cyan",
            "SPEAKER_05": "bright_yellow"
        }
        
        self.setup_layout()
    
    def setup_layout(self):
        """Setup the main layout"""
        self.layout.split_column(
            Layout(name="header", size=8),
            Layout(name="main", ratio=1),
            Layout(name="status", size=6)
        )
        
        self.layout["main"].split_row(
            Layout(name="transcription", ratio=2),
            Layout(name="speakers", ratio=1)
        )
    
    def create_header(self) -> Panel:
        """Create header panel"""
        title = Text("🎤 Premium Diart 화자 분리 시스템", style="bold blue", justify="center")
        
        info_table = Table.grid(padding=1)
        info_table.add_column(justify="left")
        info_table.add_column(justify="center")
        info_table.add_column(justify="right")
        
        # Status info
        runtime = ""
        if self.start_time:
            elapsed = time.time() - self.start_time
            runtime = f"런타임: {elapsed//3600:02.0f}:{(elapsed%3600)//60:02.0f}:{elapsed%60:02.0f}"
        
        info_table.add_row(
            f"📊 상태: {self.status}",
            f"🏷️  주제: {self.meeting_topic}",
            runtime
        )
        
        model_info = " | ".join([f"{k}: {v}" for k, v in self.model_info.items()]) if self.model_info else "모델 정보 없음"
        info_table.add_row(
            f"🤖 {model_info}",
            f"🔗 Redis: {self.redis_status}",
            f"👥 화자: {len(self.speaker_stats)}"
        )
        
        content = Columns([title, info_table], equal=True)
        return Panel(content, border_style="blue", title="시스템 정보")
    
    def create_transcription_panel(self) -> Panel:
        """Create transcription panel"""
        if not self.transcription_history:
            content = Align.center("🎙️ 음성 입력을 기다리는 중...")
        else:
            content = []
            # Show last 15 transcriptions
            for entry in self.transcription_history[-15:]:
                speaker = entry["speaker"]
                text = entry["text"]
                timestamp = entry["timestamp"]
                
                color = self.speaker_colors.get(speaker, "white")
                time_str = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")
                
                speaker_text = Text(f"[{time_str}] {speaker}", style=f"bold {color}")
                content.append(speaker_text)
                content.append(Text(f"    {text}", style="white"))
                content.append(Text(""))  # Empty line
        
        return Panel(
            "\n".join(str(c) for c in content) if isinstance(content, list) else content,
            border_style="green",
            title="🎙️ 실시간 음성 인식",
            padding=(1, 2)
        )
    
    def create_speakers_panel(self) -> Panel:
        """Create speakers statistics panel"""
        if not self.speaker_stats:
            content = Align.center("화자 정보 수집 중...")
        else:
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("화자", style="bold")
            table.add_column("발언 횟수", justify="right")
            table.add_column("총 시간", justify="right")
            table.add_column("상태")
            
            for speaker, stats in self.speaker_stats.items():
                color = self.speaker_colors.get(speaker, "white")
                status = "🎤 발언 중" if speaker == self.current_speaker else "⏸️  대기"
                
                table.add_row(
                    f"[{color}]{speaker}[/{color}]",
                    str(stats.get("count", 0)),
                    f"{stats.get('duration', 0):.1f}s",
                    status
                )
            
            content = table
        
        return Panel(content, border_style="yellow", title="👥 화자 통계")
    
    def create_status_panel(self) -> Panel:
        """Create status panel"""
        status_items = []
        
        # Current activity
        if self.current_speaker and self.last_transcription:
            current = Text(f"🎤 {self.current_speaker}: {self.last_transcription[:50]}...", 
                          style="bold green")
            status_items.append(current)
        
        # System status
        status_items.append(Text(f"💡 시스템: {self.status}", style="blue"))
        
        # Tips
        status_items.append(Text("💡 팁: Ctrl+C로 종료 | 음성을 명확하게 말씀하세요", style="dim"))
        
        content = "\n".join(str(item) for item in status_items)
        return Panel(content, border_style="cyan", title="📊 실시간 상태")
    
    def update_layout(self):
        """Update the entire layout"""
        if self.live:
            self.layout["header"].update(self.create_header())
            self.layout["transcription"].update(self.create_transcription_panel())
            self.layout["speakers"].update(self.create_speakers_panel())
            self.layout["status"].update(self.create_status_panel())
    
    def start_display(self):
        """Start the live display"""
        self.live = Live(self.layout, console=self.console, refresh_per_second=4, 
                        screen=True, auto_refresh=True)
        self.live.start()
        self.update_layout()
    
    def stop_display(self):
        """Stop the live display"""
        if self.live:
            self.live.stop()
    
    def set_status(self, status: str):
        """Update status"""
        self.status = status
        self.update_layout()
    
    def set_meeting_topic(self, topic: str):
        """Update meeting topic"""
        self.meeting_topic = topic
        self.update_layout()
    
    def set_model_info(self, info: Dict):
        """Update model information"""
        self.model_info = info
        self.update_layout()
    
    def set_redis_status(self, status: str):
        """Update Redis status"""
        self.redis_status = status
        self.update_layout()
    
    def add_transcription(self, speaker: str, text: str):
        """Add new transcription"""
        entry = {
            "speaker": speaker,
            "text": text,
            "timestamp": time.time()
        }
        
        self.transcription_history.append(entry)
        self.last_transcription = text
        self.current_speaker = speaker
        
        # Update speaker stats
        if speaker not in self.speaker_stats:
            self.speaker_stats[speaker] = {"count": 0, "duration": 0}
        
        self.speaker_stats[speaker]["count"] += 1
        self.speaker_stats[speaker]["duration"] += len(text.split()) * 0.6  # Rough estimate
        
        self.update_layout()
    
    def start_timer(self):
        """Start the timer"""
        self.start_time = time.time()

class PremiumTranscriber:
    """Premium Whisper-based transcriber"""
    
    def __init__(self, model_size: str = "small"):
        self.model_size = model_size
        self.model = None
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.compute_type = "float16" if self.device != "cpu" else "int8"
        
    def initialize(self) -> bool:
        """Initialize the Whisper model"""
        try:
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                num_workers=1
            )
            return True
        except Exception as e:
            print(f"❌ Whisper 모델 초기화 실패: {e}")
            return False
    
    def transcribe_audio(self, waveform: SlidingWindowFeature) -> str:
        """Transcribe audio waveform"""
        if not self.model:
            return ""
        
        try:
            # Convert to appropriate format
            if hasattr(waveform, 'data'):
                audio = waveform.data.squeeze()
            else:
                audio = waveform.squeeze()
            
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)
            
            # Transcribe
            segments, _ = self.model.transcribe(audio, language="ko")
            
            texts = []
            for segment in segments:
                if segment.text.strip():
                    texts.append(segment.text.strip())
            
            return " ".join(texts)
            
        except Exception as e:
            print(f"⚠️ 음성 인식 오류: {e}")
            return ""

class PremiumDiartProcessor:
    
    def __init__(self):
        self.ui = PremiumUI()
        self.transcriber = None
        self.diarization = None
        self.source = None
        self.redis_manager = None
        
        # State management
        self.is_running = False
        self.stop_event = threading.Event()
        
        # Configuration
        self.config = {}
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle termination signals"""
        print("\n🛑 종료 신호 감지...")
        self.stop_processing()
        sys.exit(0)
    
    def initialize_redis(self) -> bool:
        """Initialize Redis connection"""
        try:
            self.redis_manager = RedisCommunicationManager()
            if self.redis_manager.ping():
                self.ui.set_redis_status("연결됨")
                return True
            else:
                self.ui.set_redis_status("연결 실패")
                return False
        except Exception as e:
            self.ui.set_redis_status(f"오류: {str(e)[:20]}")
            return False
    
    def initialize_models(self) -> bool:
        """Initialize ML models"""
        try:
            self.ui.set_status("Whisper 모델 로딩 중...")
            
            # Initialize transcriber
            self.transcriber = PremiumTranscriber(self.config.get("model", "small"))
            if not self.transcriber.initialize():
                return False
            
            # Initialize diarization
            self.ui.set_status("화자 분리 모델 로딩 중...")
            
            num_speakers = self.config.get("num_speakers")
            if num_speakers:
                diarization_config = SpeakerDiarizationConfig(
                    duration=5,
                    step=0.5,
                    latency="min",
                    tau_active=0.5,
                    rho_update=0.1,
                    delta_new=0.57
                )
            else:
                diarization_config = SpeakerDiarizationConfig(
                    duration=5,
                    step=0.5,
                    latency="min"
                )
            
            self.diarization = SpeakerDiarization(diarization_config)
            
            # Update UI with model info
            model_info = {
                "Whisper": self.config.get("model", "small"),
                "Device": self.transcriber.device,
                "Speakers": str(num_speakers) if num_speakers else "Auto"
            }
            self.ui.set_model_info(model_info)
            
            return True
            
        except Exception as e:
            print(f"❌ 모델 초기화 실패: {e}")
            traceback.print_exc()
            return False
    
    def initialize_audio_source(self) -> bool:
        """Initialize audio source"""
        try:
            if self.config["mode"] == "microphone":
                self.ui.set_status("마이크 초기화 중...")
                
                # Get microphone device
                mic_device = self.config.get("mic_device")
                device_id = mic_device.get("id") if mic_device else None
                
                # Create microphone source
                self.source = MicrophoneAudioSource(16000, device=device_id)
                
                device_name = mic_device.get("name", "기본 장치") if mic_device else "기본 장치"
                self.ui.set_status(f"마이크 준비 완료: {device_name}")
                
            else:
                # File mode (if needed in future)
                pass
            
            return True
            
        except Exception as e:
            print(f"❌ 오디오 소스 초기화 실패: {e}")
            return False
    
    def send_redis_message(self, msg_type: MessageType, data: Dict):
        """Send message to Redis"""
        if self.redis_manager:
            try:
                self.redis_manager.send_message(
                    queue="transcription",
                    msg_type=msg_type,
                    data=data,
                    sender="premium_diart"
                )
            except Exception as e:
                print(f"⚠️ Redis 메시지 전송 실패: {e}")
    
    def on_transcription_result(self, result: List[Tuple[str, str]]):
        """Handle transcription results"""
        if not result:
            return
        
        for speaker, text in result:
            if text.strip():
                # Update UI
                self.ui.add_transcription(speaker, text)
                
                # Send to Redis
                transcription_data = {
                    'speaker_id': speaker,
                    'text': text,
                    'timestamp': time.time()
                }
                self.send_redis_message(MessageType.TRANSCRIPTION, transcription_data)
    
    def start_processing(self) -> bool:
        """Start the processing pipeline"""
        try:
            # Start UI
            self.ui.start_display()
            self.ui.start_timer()
            
            # Initialize components
            if not self.initialize_models():
                return False
            
            if not self.initialize_audio_source():
                return False
            
            self.initialize_redis()
            
            # Send start message
            start_data = {
                'mode': self.config["mode"],
                'model': self.config.get("model", "small"),
                'num_speakers': self.config.get("num_speakers"),
                'topic': self.config.get("meeting_topic", "회의 주제"),
                'timestamp': time.time()
            }
            self.send_redis_message(MessageType.START, start_data)
            
            self.ui.set_status("음성 처리 시작")
            self.ui.set_meeting_topic(self.config.get("meeting_topic", "회의 주제"))
            
            # Start processing pipeline
            self.is_running = True
            
            def concat_func(chunks, collar=0.05):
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
            
            # Create processing pipeline
            stream = self.source.stream()
            
            stream.pipe(
                dops.rearrange_audio_stream(),
                self.diarization,
                ops.buffer_with_count(count=4),
                ops.map(lambda chunks: concat_func(chunks)),
                ops.filter(lambda x: x is not None),
                ops.starmap(self.process_chunk)
            ).subscribe(
                on_next=self.on_transcription_result,
                on_error=self.on_error,
                on_completed=self.on_completed
            )
            
            # Start audio stream
            if self.config["mode"] == "microphone":
                # Keep processing until stopped
                while self.is_running and not self.stop_event.is_set():
                    time.sleep(0.1)
            
            return True
            
        except Exception as e:
            print(f"❌ 처리 시작 실패: {e}")
            traceback.print_exc()
            return False
    
    def process_chunk(self, annotation: Annotation, waveform: SlidingWindowFeature) -> List[Tuple[str, str]]:
        """Process audio chunk"""
        try:
            # Transcribe the waveform
            text = self.transcriber.transcribe_audio(waveform)
            
            if not text:
                return []
            
            # Get speaker information from annotation
            results = []
            
            if annotation:
                # Map text to speakers based on annotation
                for segment, _, speaker in annotation.itertracks(yield_label=True):
                    if text:  # Simple mapping for now
                        results.append((speaker, text))
                        break
            else:
                # No speaker info, use default
                results.append(("SPEAKER_00", text))
            
            return results
            
        except Exception as e:
            print(f"⚠️ 청크 처리 오류: {e}")
            return []
    
    def on_error(self, error):
        """Handle processing errors"""
        print(f"❌ 처리 오류: {error}")
        self.ui.set_status(f"오류: {str(error)[:30]}")
    
    def on_completed(self):
        """Handle processing completion"""
        print("✅ 처리 완료")
        self.stop_processing()
    
    def stop_processing(self):
        """Stop processing"""
        self.is_running = False
        self.stop_event.set()
        
        # Send stop message
        stop_data = {
            'total_speakers': len(self.ui.speaker_stats),
            'timestamp': time.time()
        }
        self.send_redis_message(MessageType.STOP, stop_data)
        
        # Cleanup
        if self.source:
            try:
                self.source.close()
            except:
                pass
        
        if self.redis_manager:
            try:
                self.redis_manager.close()
            except:
                pass
        
        self.ui.stop_display()
    
    def run(self, config: Dict):
        """Main run method"""
        self.config = config
        
        try:
            success = self.start_processing()
            if not success:
                print("❌ 처리 시작 실패")
                return False
                
        except KeyboardInterrupt:
            print("\n🛑 사용자 중단")
        except Exception as e:
            print(f"❌ 예상치 못한 오류: {e}")
            traceback.print_exc()
        finally:
            self.stop_processing()
        
        return True

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="🎤 Premium Diart 화자 분리 프로세서",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  python diart_processor.py --source microphone --model small
  python diart_processor.py --source microphone --speakers 3 --topic "프로젝트 회의"
        """
    )
    
    parser.add_argument('--source', choices=['microphone'], default='microphone',
                       help='입력 소스 (현재 microphone만 지원)')
    parser.add_argument('--model', choices=['tiny', 'base', 'small', 'medium', 'large'], 
                       default='small', help='Whisper 모델 크기 (기본: small)')
    parser.add_argument('--speakers', type=int, default=None,
                       help='화자 수 (미지정시 자동 감지)')
    parser.add_argument('--topic', type=str, default='회의 주제',
                       help='회의 주제')
    parser.add_argument('--device', type=int, default=None,
                       help='마이크 장치 ID (미지정시 자동 선택)')
    
    return parser.parse_args()

def select_microphone_device(device_id: Optional[int] = None) -> Optional[Dict]:
    """Select microphone device"""
    mics = list_microphones()
    
    if not mics:
        print("❌ 사용 가능한 마이크를 찾을 수 없습니다.")
        return None
    
    if device_id is not None:
        # Use specified device
        for mic in mics:
            if mic['id'] == device_id:
                return mic
        print(f"⚠️ 장치 ID {device_id}를 찾을 수 없습니다. 첫 번째 장치를 사용합니다.")
    
    # Use first available microphone
    return mics[0]

def main():
    """Main function"""
    # Parse arguments
    args = parse_arguments()
    
    # Select microphone
    mic_device = select_microphone_device(args.device)
    if not mic_device:
        print("mic 없음")
    
    print(f"🎤 선택된 마이크: {mic_device['name']}")
    
    # Create configuration
    config = {
        'mode': args.source,
        'model': args.model,
        'num_speakers': args.speakers,
        'meeting_topic': args.topic,
        'mic_device': mic_device
    }


    # Create and run processor
    processor = PremiumDiartProcessor()
    success = processor.run(config)
    
    #return 0 if success else 1

if __name__ == "__main__":
    main()