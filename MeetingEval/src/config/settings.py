"""
설정 모듈
"""
from pathlib import Path
from typing import Dict, Any
import os
import torch
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# 기본 디렉토리 설정
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

# 오디오 설정
AUDIO_SETTINGS: Dict[str, Any] = {
    "sample_rate": 16000,  # 샘플링 레이트 (Hz)
    "chunk_duration": 2.0,  # 청크 길이 (초)
    "channels": 1,  # 채널 수 (모노)
    "device": None,  # 오디오 장치 (None: 기본값)
    "format": "float32",  # 오디오 포맷
    "silence_threshold": 0.01,  # 무음 임계값
    "min_speech_duration": 0.5,  # 최소 발화 길이 (초)
    "min_silence_duration": 0.5,  # 최소 무음 길이 (초)
}

# Whisper 설정
WHISPER_SETTINGS: Dict[str, Any] = {
    "model_size": "base",  # 모델 크기 (tiny, base, small, medium, large)
    "device": "mps" if torch.backends.mps.is_available() else "cpu",  # 디바이스 (MPS 우선, 없으면 CPU)
    "compute_type": "float32",  # 계산 타입 (float16, float32)
    "language": "ko",  # 언어
    "beam_size": 5,  # 빔 서치 크기
    "best_of": 5,  # 최적 결과 수
    "temperature": 0.0,  # 샘플링 온도
    "condition_on_previous_text": True,  # 이전 텍스트 기반 조건화
    "initial_prompt": None,  # 초기 프롬프트
    "vad_filter": True,  # 음성 활동 감지 필터 사용
    "vad_parameters": {  # VAD 파라미터
        "min_silence_duration_ms": 500,  # 최소 무음 길이 (ms)
        "speech_pad_ms": 100,  # 발화 패딩 (ms)
        "threshold": 0.5,  # VAD 임계값
    },
}

# Diart 설정
DIART_SETTINGS: Dict[str, Any] = {
    "duration": 5.0,  # 세그먼트 길이 (초)
    "step": 0.5,  # 스텝 크기 (초)
    "latency": 0.5,  # 지연 시간 (초)
    "tau_active": 0.5,  # 활성 임계값
    "rho_update": 0.5,  # 업데이트 임계값
    "delta_new": 0.5,  # 신규 화자 임계값
    "device": "mps",  # 디바이스 (cpu, cuda, mps)
    "min_speakers": 1,  # 최소 화자 수
    "max_speakers": 10,  # 최대 화자 수
}

# LLM 설정 (Gemma-3-270M)
LLM_SETTINGS: Dict[str, Any] = {
    "model_name": "google/gemma-3-270m",  # 모델 이름
    "device": "mps" if torch.backends.mps.is_available() else "cpu",  # 디바이스 (MPS 우선, 없으면 CPU)
    "torch_dtype": "float16",  # 메모리 절약을 위한 데이터 타입
    "max_new_tokens": 200,  # 최대 생성 토큰 수 (평가용)
    "max_summary_tokens": 500,  # 요약용 최대 토큰 수
    "temperature": 0.7,  # 샘플링 온도
    "do_sample": True,  # 샘플링 사용
    "pad_token_id": 0,  # 패딩 토큰 ID
    "system_prompt": """당신은 회의 평가 전문가입니다.
    회의 내용을 분석하고 평가하여 다음 항목을 제공해야 합니다:
    1. 주제 일치성 (0-10): 발언이 회의 주제와 얼마나 관련이 있는지
    2. 신규성 (0-10): 발언이 새로운 정보나 관점을 제공하는지
    3. 기여도: 전체 회의에서의 기여 정도
    평가는 객관적이고 건설적이어야 합니다.""",
}

# 웹 인터페이스 설정
WEB_SETTINGS: Dict[str, Any] = {
    "host": "localhost",  # 호스트
    "port": 8000,  # 포트
    "debug": False,  # 디버그 모드
    "reload": False,  # 자동 리로드
    "workers": 1,  # 워커 수
    "log_level": "info",  # 로그 레벨
}

# 저장소 설정
STORAGE_SETTINGS: Dict[str, Any] = {
    "transcripts_dir": OUTPUT_DIR / "transcripts",  # 변환문 저장 디렉토리
    "summaries_dir": OUTPUT_DIR / "summaries",  # 요약 저장 디렉토리
    "evaluations_dir": OUTPUT_DIR / "evaluations",  # 평가 저장 디렉토리
    "audio_dir": DATA_DIR / "audio",  # 오디오 파일 저장 디렉토리
    "temp_dir": OUTPUT_DIR / "temp",  # 임시 파일 저장 디렉토리
}

# 환경 변수 설정
ENV_SETTINGS: Dict[str, Any] = {
    "openai_api_key": os.getenv("OPENAI_API_KEY", ""),  # OpenAI API 키
    "huggingface_token": os.getenv("HUGGINGFACE_TOKEN", ""),  # HuggingFace 토큰
    "model_cache_dir": os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "models")),  # 모델 캐시 디렉토리
    "temp_dir": os.getenv("TEMP_DIR", str(OUTPUT_DIR / "temp")),  # 임시 파일 디렉토리
    "log_level": os.getenv("LOG_LEVEL", "INFO"),  # 로그 레벨
    "debug": os.getenv("DEBUG", "False").lower() == "true",  # 디버그 모드
}

# 디렉토리 생성
for dir_path in STORAGE_SETTINGS.values():
    if isinstance(dir_path, Path):
        dir_path.mkdir(parents=True, exist_ok=True)

for dir_path in [Path(ENV_SETTINGS["model_cache_dir"]), Path(ENV_SETTINGS["temp_dir"])]:
    dir_path.mkdir(parents=True, exist_ok=True) 