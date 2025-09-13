# Real-time Meeting Evaluation System

## Overview
LLM-powered on-device real-time meeting evaluation program using diart for speaker diarization and transcription.

## Architecture
- **diart_process**: Real-time speech-to-text and speaker diarization using diart and Whisper
- **llm_process**: Sentence evaluation using Korean-Bllossom LLM model
- **interface_process**: Web interface for real-time display and meeting control
- **shared**: Shared utilities and inter-process communication

## Conda Environments
- `diart`: For diart and speech processing
- `llm`: For LLM inference
- `interface`: For web interface

## Pipeline
1. User inputs meeting participants and topic
2. Real-time audio processing with speaker diarization
3. Sentence evaluation for topic relevance and novelty
4. Live score tracking and visualization
5. Meeting summary and PDF report generation