"""
Diart 서비스 (음성 처리 및 화자 분리)
"""
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from typing import List, Dict
import json
from pathlib import Path
import tempfile
import shutil

from ..stt.whisper_processor import WhisperProcessor
from ..stt.diart_processor import DiartProcessor
from ..config.settings import STORAGE_SETTINGS

logger = logging.getLogger(__name__)

app = FastAPI(title="Diart Service")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 프로세서 초기화
whisper_processor = WhisperProcessor()
diart_processor = DiartProcessor()

@app.post("/process-audio")
async def process_audio(file: UploadFile = File(...)) -> Dict:
    """오디오 파일 처리"""
    try:
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        # 화자 분리 및 음성 인식
        segments = diart_processor.process_audio(temp_path)
        transcripts = whisper_processor.process_audio(temp_path)

        # 결과 통합
        results = []
        for segment in segments:
            speaker_id = segment["speaker"]
            start_time = segment["start"]
            end_time = segment["end"]
            
            # 해당 시간대의 텍스트 찾기
            segment_text = ""
            for transcript in transcripts:
                if (transcript["start"] >= start_time and 
                    transcript["end"] <= end_time):
                    segment_text += transcript["text"] + " "
            
            results.append({
                "speaker_id": speaker_id,
                "start_time": start_time,
                "end_time": end_time,
                "text": segment_text.strip()
            })

        # 임시 파일 삭제
        Path(temp_path).unlink()

        return {
            "status": "success",
            "segments": results
        }

    except Exception as e:
        logger.error(f"오디오 처리 중 오류 발생: {str(e)}")
        return {
            "status": "error",
            "message": str(e)
        }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000) 