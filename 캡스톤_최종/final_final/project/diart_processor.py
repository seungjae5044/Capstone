import asyncio
import json
import logging
import os
import sys
import traceback
from contextlib import contextmanager
from typing import Dict, List, Tuple

import aiohttp
import diart.operators as dops
import numpy as np
import rx.operators as ops
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import MicrophoneAudioSource
from faster_whisper import WhisperModel
from pyannote.core import Annotation, Segment, SlidingWindow, SlidingWindowFeature

from config import (API_HOST, API_PORT, CHUNK_DURATION, ENDPOINT_TRANSCRIPTION, 
                    SAMPLE_RATE, STEP_DURATION)

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@contextmanager
def suppress_stdout():
    """Whisper 로그 억제"""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def concat(chunks, collar=0.05):
    """연속된 예측과 오디오를 연결"""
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

class FasterWhisperTranscriber:
    def __init__(self, model_size="small", device="cpu", compute_type="int8"):
        """Faster Whisper 모델 초기화"""
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._buffer = ""
        logger.info(f"Faster Whisper 모델 로드 완료: {model_size}")

    def transcribe(self, waveform):
        """오디오를 텍스트로 변환"""
        audio = waveform.data.astype("float32").reshape(-1)
        
        with suppress_stdout():
            segments, info = self.model.transcribe(
                audio,
                language="ko",
                initial_prompt=self._buffer,
                word_timestamps=True
            )
            
            # 세그먼트를 텍스트로 변환
            transcription = {
                "text": "",
                "segments": [],
                "language": info.language
            }
            
            for segment in segments:
                segment_data = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "words": []
                }
                
                for word in segment.words:
                    word_data = {
                        "start": word.start,
                        "end": word.end,
                        "word": word.word
                    }
                    segment_data["words"].append(word_data)
                
                transcription["segments"].append(segment_data)
                transcription["text"] += segment.text + " "
            
            transcription["text"] = transcription["text"].strip()
            self._buffer += transcription["text"] + " "
            
            # 버퍼 크기 제한
            if len(self._buffer) > 1000:
                self._buffer = self._buffer[-500:]
        
        return transcription

    def identify_speakers(self, transcription, diarization, time_shift):
        """화자 식별 및 텍스트 할당"""
        speaker_captions = []
        
        for segment in transcription["segments"]:
            if not segment["words"]:
                continue
                
            # 세그먼트 시간 범위에 맞게 diarization 자르기
            start = time_shift + segment["words"][0]["start"]
            end = time_shift + segment["words"][-1]["end"]
            dia = diarization.crop(Segment(start, end))
            
            # 화자 할당
            speakers = dia.labels()
            num_speakers = len(speakers)
            
            if num_speakers == 0:
                caption = {"speaker_id": -1, "text": segment["text"]}
            elif num_speakers == 1:
                spk_id = int(speakers[0].split("speaker")[1])
                caption = {"speaker_id": spk_id, "text": segment["text"]}
            else:
                # 여러 화자가 있을 경우 가장 많이 말한 화자 선택
                max_speaker = int(np.argmax([
                    dia.label_duration(spk) for spk in speakers
                ]))
                caption = {"speaker_id": max_speaker, "text": segment["text"]}
            
            speaker_captions.append(caption)
        
        return speaker_captions

    def __call__(self, diarization, waveform):
        """메인 처리 함수"""
        # 1단계: 텍스트 변환
        transcription = self.transcribe(waveform)
        
        # 2단계: 화자 할당
        time_shift = waveform.sliding_window.start
        speaker_transcriptions = self.identify_speakers(transcription, diarization, time_shift)
        
        return speaker_transcriptions

class DiartProcessor:
    def __init__(self):
        """Diart 프로세서 초기화"""
        self.config = SpeakerDiarizationConfig(
            duration=CHUNK_DURATION,
            step=STEP_DURATION,
            latency="min",
            tau_active=0.5,
            rho_update=0.1,
            delta_new=0.57
        )
        
        self.diarization = SpeakerDiarization(self.config)
        self.source = MicrophoneAudioSource(self.config.step)
        self.transcriber = FasterWhisperTranscriber(model_size="small")
        
        # HTTP 세션
        self.session = None
        
        # 배치 크기 설정
        self.transcription_duration = 2
        self.batch_size = int(self.transcription_duration // self.config.step)
        
        logger.info("Diart 프로세서 초기화 완료")

    async def create_session(self):
        """HTTP 세션 생성"""
        self.session = aiohttp.ClientSession()
        logger.info("HTTP 세션 생성 완료")

    async def send_transcription(self, speaker_transcriptions):
        """변환된 텍스트를 HTTP API로 전송"""
        if not self.session:
            return
            
        for caption in speaker_transcriptions:
            if caption["text"].strip():  # 빈 텍스트가 아닌 경우만
                message = {
                    "speaker_id": caption["speaker_id"],
                    "text": caption["text"],
                    "timestamp": asyncio.get_event_loop().time()
                }
                
                try:
                    url = f"http://{API_HOST}:{API_PORT}{ENDPOINT_TRANSCRIPTION}"
                    async with self.session.post(url, json=message) as response:
                        if response.status == 200:
                            logger.info(f"전송 성공: 화자 {caption['speaker_id']} - {caption['text']}")
                        else:
                            logger.error(f"전송 실패: {response.status}")
                except Exception as e:
                    logger.error(f"HTTP 전송 실패: {e}")

    def process_audio(self):
        """오디오 처리 파이프라인"""
        def on_next(speaker_transcriptions):
            # 비동기 함수를 동기적으로 실행
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self.send_transcription(speaker_transcriptions))
            else:
                # 루프가 실행되지 않는 경우 직접 실행
                asyncio.run(self.send_transcription(speaker_transcriptions))
        
        def on_error(error):
            logger.error(f"오디오 처리 오류: {error}")
            traceback.print_exc()
        
        # 오디오 스트림 처리 파이프라인
        self.source.stream.pipe(
            # 5초 청크로 오디오 스트림 재구성
            dops.rearrange_audio_stream(
                self.config.duration, self.config.step, self.config.sample_rate
            ),
            # 배치가 가득 찰 때까지 대기
            ops.buffer_with_count(count=self.batch_size),
            # 화자 분리 예측
            ops.map(self.diarization),
            # 500ms 예측/청크를 2초 청크로 연결
            ops.map(concat),
            # 음성이 없는 청크 무시
            ops.filter(lambda ann_wav: ann_wav[0].get_timeline().duration() > 0),
            # 화자 인식 텍스트 변환
            ops.starmap(self.transcriber),
        ).subscribe(
            on_next=on_next,
            on_error=on_error
        )

    async def run(self):
        """메인 실행 함수"""
        try:
            logger.info("HTTP 세션 생성 시작...")
            await self.create_session()
            logger.info("음성 처리를 시작합니다...")
            
            # 오디오 처리 시작
            logger.info("오디오 처리 파이프라인 설정 중...")
            self.process_audio()
            logger.info("오디오 처리 파이프라인 설정 완료")
            
            # 마이크 입력 시작
            logger.info("마이크 입력 시작 중...")
            self.source.read()
            logger.info("마이크 입력 시작 완료")
            
            # 무한 루프로 프로세스 유지
            logger.info("메인 루프 시작...")
            while True:
                await asyncio.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("프로세스 종료 요청됨")
        except Exception as e:
            logger.error(f"실행 중 오류 발생: {e}")
            traceback.print_exc()
        finally:
            if self.session:
                await self.session.close()

async def main():
    """메인 함수"""
    processor = DiartProcessor()
    await processor.run()

if __name__ == "__main__":
    asyncio.run(main()) 