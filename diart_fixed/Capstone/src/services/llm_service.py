"""
LLM 서비스 (텍스트 평가)
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from typing import List, Dict
from pydantic import BaseModel
from datetime import datetime

from ..llm.evaluator import LocalLLMEvaluator, EvaluationResult

logger = logging.getLogger(__name__)

app = FastAPI(title="LLM Service")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 평가기 초기화
evaluator = LocalLLMEvaluator()

class EvaluationRequest(BaseModel):
    """평가 요청 데이터 모델"""
    text: str
    speaker_id: int
    topic: str

class EvaluationResponse(BaseModel):
    """평가 응답 데이터 모델"""
    text: str
    speaker_id: int
    topic_relevance: float
    novelty: float
    timestamp: datetime
    contribution_ratio: float

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_text(request: EvaluationRequest) -> EvaluationResponse:
    """텍스트 평가"""
    try:
        result = evaluator.evaluate(
            text=request.text,
            speaker_id=request.speaker_id,
            topic=request.topic
        )
        return EvaluationResponse(
            text=result.text,
            speaker_id=result.speaker_id,
            topic_relevance=result.topic_relevance,
            novelty=result.novelty,
            timestamp=result.timestamp,
            contribution_ratio=result.contribution_ratio
        )
    except Exception as e:
        logger.error(f"평가 중 오류 발생: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/speaker-stats")
async def get_speaker_stats() -> Dict:
    """화자별 통계 조회"""
    try:
        return evaluator.get_speaker_stats()
    except Exception as e:
        logger.error(f"통계 조회 중 오류 발생: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/performance-stats")
async def get_performance_stats() -> Dict:
    """전체 성능 통계 조회"""
    try:
        return evaluator.get_performance_stats()
    except Exception as e:
        logger.error(f"통계 조회 중 오류 발생: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001) 