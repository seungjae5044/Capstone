"""
프로젝트 설정 파일
"""
import os
from pathlib import Path
from typing import Dict, Any

# 프로젝트 루트 디렉토리
ROOT_DIR = Path(__file__).parent.parent

# 오디오 설정
AUDIO_SETTINGS = {
    "sample_rate": 16000,
    "chunk_duration": 3.0,  # 초
    "channels": 1,
    "device": None,  # 기본 오디오 장치 사용
}

# Whisper 설정
WHISPER_SETTINGS = {
    "model_size": "medium",  # tiny, base, small, medium, large-v3
    "device": "cpu",  # Apple Silicon에서는 CPU가 더 안정적
    "compute_type": "int8",  # 메모리 절약 및 속도 향상
    "language": "ko",
    "beam_size": 2,
    "best_of": 2,
    "temperature": 0.0,
    "condition_on_previous_text": True,
    "vad_filter": True,
    "vad_parameters": {
        "min_silence_duration_ms": 500,
    },
}

# Diart 설정
DIART_SETTINGS = {
    "duration": 5.0,
    "step": 0.5,
    "latency": "min",
    "tau_active": 0.3,
    "rho_update": 0.1,
    "delta_new": 0.57,
    "device": "cpu",  # Apple Silicon에서는 CPU가 더 안정적
}

# LLM 설정
LLM_SETTINGS = {
    "model": "gpt-4",  # 또는 다른 모델
    "temperature": 0.7,
    "max_tokens": 1000,
    "evaluation_criteria": {
        "topic_relevance": {
            "weight": 0.6,
            "description": "주제와의 관련성 (1-10)",
        },
        "novelty": {
            "weight": 0.4,
            "description": "신규성 (1-10)",
        },
    },
}

# 웹 인터페이스 설정
WEB_SETTINGS = {
    "host": "localhost",
    "port": 8000,
    "debug": True,
    "cors_origins": ["http://localhost:3000"],  # React 개발 서버
}

# 파일 저장 설정
STORAGE_SETTINGS = {
    "transcripts_dir": ROOT_DIR / "data" / "transcripts",
    "summaries_dir": ROOT_DIR / "data" / "summaries",
    "audio_dir": ROOT_DIR / "data" / "audio",
}

# 필요한 디렉토리 생성
for dir_path in STORAGE_SETTINGS.values():
    dir_path.mkdir(parents=True, exist_ok=True)

# 환경 변수에서 설정 로드
def load_env_settings() -> Dict[str, Any]:
    """환경 변수에서 설정을 로드합니다."""
    import dotenv
    dotenv.load_dotenv()
    
    settings = {}
    
    # OpenAI API 키
    if api_key := os.getenv("OPENAI_API_KEY"):
        settings["openai_api_key"] = api_key
    
    # HuggingFace API 키 (Diart용)
    if hf_key := os.getenv("HUGGINGFACE_API_KEY"):
        settings["huggingface_api_key"] = hf_key
    
    return settings

# 환경 변수 설정 로드
ENV_SETTINGS = load_env_settings() 