# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Korean language meeting transcription and evaluation system that combines:
- **Speaker diarization** using the Diart library with Whisper for real-time speech recognition
- **AI-powered meeting evaluation** using Qwen LLM to assess statement relevance and novelty

## Architecture

### Core Components

1. **corrected_diart.py** - Main speaker diarization and transcription system
   - `OptimizedTranscriber`: Handles Whisper-based speech recognition with context management
   - `CorrectedDiartProcessor`: Manages the entire pipeline for file or real-time microphone processing
   - `BeautifulTerminal`: Rich console output with speaker color coding

2. **meeting_evaluator.py** - AI-powered meeting statement evaluation
   - `MeetingEvaluator`: Uses Qwen model to evaluate meeting statements on topic relevance and novelty
   - Supports MPS (Metal Performance Shaders), CUDA, and CPU backends

### Key Technical Details

#### Speaker Diarization Pipeline
- Uses `SpeakerDiarizationConfig` with optimized parameters for Korean speech
- Processing pipeline: Audio → Rearrange → Batch → Diarization → Concat → Transcription
- Real-time processing uses sounddevice with chunked audio processing
- File processing expects `data1.wav` in the project root

#### Speech Recognition
- Whisper model with Korean language support and VAD filtering
- Context management with duplicate detection using Jaccard similarity
- Configurable chunk sizes (1-10 seconds) for balancing speed vs accuracy

#### Meeting Evaluation
- Few-shot prompting for topic relevance (1-10) and novelty (1-10) scoring
- Robust response parsing with fallback evaluation
- Context-aware evaluation using previous statements

## Common Development Tasks

### Running the Speaker Diarization System
```bash
python corrected_diart.py
```
The system will prompt for:
- Input mode (file: data1.wav or real-time microphone)
- Whisper model size (tiny, base, small, medium, large)
- Number of speakers (or auto-detection)
- STT chunk size (1-10 seconds)

### Running the Meeting Evaluator
```bash
python meeting_evaluator.py
```
This runs with mock Korean meeting data for testing.

## Dependencies

### Required Libraries
- **Audio Processing**: `torch`, `soundfile`, `sounddevice`, `faster-whisper`
- **Speaker Diarization**: `diart`, `pyannote.core`
- **AI Evaluation**: `transformers` (for Qwen model)
- **UI**: `rich` (for beautiful terminal output)
- **Utilities**: `numpy`, `rx` (reactive extensions)

### GPU Acceleration
- CUDA support for GPU acceleration
- MPS (Metal Performance Shaders) support for Apple Silicon
- Automatic fallback to CPU if GPU unavailable

## File Structure and Conventions

### Audio Processing
- Input file should be named `data1.wav` for file processing mode
- Sample rate: 16kHz (automatically handled)
- Supports both mono and stereo input

### Output Files
- Transcription results saved as `corrected_diart_result_YYYYMMDD_HHMMSS.txt`
- Console output uses speaker color coding for visual distinction

### Model Configuration
- Whisper models: Use `small` for Korean language balance of speed/accuracy
- Qwen model: Default to `Qwen/Qwen3-1.7B` for evaluation tasks
- Diart config: Optimized for Korean speech with 3-second duration, 0.25-second steps

## Korean Language Considerations

- Whisper configured specifically for Korean (`language="ko"`)
- Meeting evaluation prompts use English for better model performance
- Context management handles Korean text with proper encoding (UTF-8)
- Jaccard similarity for Korean duplicate detection
