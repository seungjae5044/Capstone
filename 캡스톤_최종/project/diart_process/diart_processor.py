"""
Real-time speech-to-text and speaker diarization using diart and Whisper
Based on Capstone project implementation
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'shared'))

import threading
import time
import logging
import traceback
from contextlib import contextmanager
import numpy as np
from typing import Dict, List, Optional
import queue

import diart.operators as dops
import rich
import rx.operators as ops
# Use simple transcription without external whisper
import torch
import torchaudio
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import MicrophoneAudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow, Segment

from redis_communication import RedisCommunicationManager, MessageType

@contextmanager
def suppress_stdout():
    """Suppress stdout to avoid Whisper progress bars"""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def concat(chunks, collar=0.05):
    """
    Concatenate predictions and audio
    given a list of `(diarization, waveform)` pairs
    and merge contiguous single-speaker regions
    with pauses shorter than `collar` seconds.
    """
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

class MockTranscriber:
    def __init__(self, model="small", device=None):
        self._buffer = ""
        self._counter = 0

    def transcribe(self, waveform):
        """Mock transcription for testing"""
        self._counter += 1
        
        # Generate mock transcription based on audio length
        duration = len(waveform.data) / 16000  # seconds
        
        mock_texts = [
            "안녕하세요, 회의를 시작하겠습니다.",
            "오늘 논의할 주제는 프로젝트 진행상황입니다.",
            "네, 좋은 의견이네요.",
            "다음 단계로 넘어가겠습니다.",
            "질문이 있으시면 말씀해주세요.",
            "회의를 마치겠습니다. 수고하셨습니다."
        ]
        
        text = mock_texts[self._counter % len(mock_texts)]
        
        return {
            "text": text,
            "segments": [{"text": text, "start": 0, "end": duration}]
        }

    def identify_speakers(self, transcription, diarization, time_shift):
        """Iterate over transcription segments to assign speakers - simplified for basic whisper"""
        speaker_captions = []
        
        # For basic whisper, we get the full text without word-level timestamps
        text = transcription.get("text", "").strip()
        if not text:
            return speaker_captions
            
        # Get the duration of the audio segment
        duration = diarization.get_timeline().duration()
        if duration == 0:
            return [((-1, text))]
            
        # Find the dominant speaker for this segment
        speakers = diarization.labels()
        if len(speakers) == 0:
            caption = (-1, text)
        elif len(speakers) == 1:
            spk_id = int(speakers[0].split("speaker")[1])
            caption = (spk_id, text)
        else:
            # Find speaker with most time in this segment
            max_duration = 0
            max_speaker = -1
            for spk in speakers:
                spk_duration = diarization.label_duration(spk)
                if spk_duration > max_duration:
                    max_duration = spk_duration
                    max_speaker = int(spk.split("speaker")[1])
            caption = (max_speaker, text)
            
        speaker_captions.append(caption)
        return speaker_captions

    def __call__(self, diarization, waveform):
        transcription = self.transcribe(waveform)
        self._buffer += transcription["text"]
        time_shift = waveform.sliding_window.start
        speaker_transcriptions = self.identify_speakers(transcription, diarization, time_shift)
        return speaker_transcriptions

class DiartProcessor:
    def __init__(self, comm_manager: RedisCommunicationManager):
        self.comm_manager = comm_manager
        self.diarization = None
        self.asr = None
        self.source = None
        self.is_running = False
        self.speaker_colors = {}
        self.color_palette = [
            '\033[91m',  # Red
            '\033[92m',  # Green  
            '\033[94m',  # Blue
            '\033[95m',  # Magenta
            '\033[96m',  # Cyan
            '\033[93m',  # Yellow
        ]
        self.reset_color = '\033[0m'
        
    def initialize_models(self):
        """Initialize diart and whisper models"""
        try:
            # Suppress whisper logging
            logging.getLogger("whisper").setLevel(logging.ERROR)
            
            print("Loading Mock Transcriber...")
            self.asr = MockTranscriber(model="small")
            
            print("Initializing diart...")
            config = SpeakerDiarizationConfig(
                duration=5,
                step=0.5,
                latency="min",
                tau_active=0.5,
                rho_update=0.1,
                delta_new=0.57,
                sample_rate=16000  # Changed to match standard audio
            )
            self.diarization = SpeakerDiarization(config)
            
            # Initialize microphone source
            self.source = MicrophoneAudioSource(16000, device=0)
            
            print("Models initialized successfully")
            return True
        except Exception as e:
            print(f"Error initializing models: {e}")
            return False
    
    def assign_speaker_color(self, speaker_id: int) -> str:
        """Assign a color to a speaker"""
        if speaker_id not in self.speaker_colors:
            color_idx = len(self.speaker_colors) % len(self.color_palette)
            self.speaker_colors[speaker_id] = self.color_palette[color_idx]
        return self.speaker_colors[speaker_id]
    
    def colorize_transcription(self, transcription):
        """
        Unify a speaker-aware transcription represented as
        a list of `(speaker: int, text: str)` pairs
        into a single text colored by speakers.
        """
        result = []
        for speaker, text in transcription:
            if speaker == -1:
                result.append(f"[Unknown]: {text}")
            else:
                color = self.assign_speaker_color(speaker)
                result.append(f"{color}[Speaker {speaker}]: {text}{self.reset_color}")
                
                # Send transcription to LLM process
                self.comm_manager.send_message(
                    'transcription',
                    MessageType.TRANSCRIPTION,
                    {
                        'text': text,
                        'speaker_id': f"speaker_{speaker}",
                        'timestamp': time.time()
                    },
                    'diart'
                )
        return result
    
    def on_transcription(self, transcription):
        """Handle transcription results"""
        colored_text = self.colorize_transcription(transcription)
        for line in colored_text:
            print(line)
    
    def start_processing(self):
        """Start real-time audio processing using diart stream"""
        if not self.initialize_models():
            return False
        
        self.is_running = True
        
        try:
            # Set up the processing pipeline based on Capstone implementation
            transcription_duration = 2
            batch_size = int(transcription_duration // 0.5)  # config.step
            
            print("Real-time transcription started. Press Ctrl+C to stop.")
            
            # Create the processing pipeline
            self.source.stream.pipe(
                dops.rearrange_audio_stream(5, 0.5, 16000),  # duration, step, sample_rate
                ops.buffer_with_count(count=batch_size),
                ops.map(self.diarization),
                ops.map(concat),
                ops.filter(lambda ann_wav: ann_wav[0].get_timeline().duration() > 0),
                ops.starmap(self.asr),
                ops.map(self.on_transcription),
            ).subscribe(
                on_next=lambda x: None,  # Already handled in on_transcription
                on_error=lambda _: traceback.print_exc()
            )
            
            # Listen for stop commands while processing
            while self.is_running:
                msg = self.comm_manager.receive_message('control', timeout=0.1)
                if msg and msg.type == MessageType.STOP:
                    break
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\nStopping transcription...")
        except Exception as e:
            print(f"Error in audio processing: {e}")
            traceback.print_exc()
        finally:
            self.stop_processing()
        
        return True
    
    def stop_processing(self):
        """Stop audio processing"""
        self.is_running = False
        if self.source:
            try:
                self.source.close()
            except:
                pass
        print("Audio processing stopped")

def main():
    comm_manager = RedisCommunicationManager()
    processor = DiartProcessor(comm_manager)
    
    # Wait for meeting start signal
    print("Waiting for meeting start signal...")
    while True:
        msg = comm_manager.receive_message('control', timeout=1.0)
        if msg and msg.type == MessageType.START:
            print(f"Meeting started: {msg.data}")
            break
    print("Start Process")
    
    # Start processing
    processor.start_processing()

if __name__ == "__main__":
    main()