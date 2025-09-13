"""
MeetingProgram 핵심 설정 모듈
Apple Silicon MacBook Air M1 16GB 환경에 최적화
"""
from pathlib import Path
from typing import Dict, Any, Optional
import os
import torch
from dotenv import load_dotenv
import logging

# .env 파일 로드
load_dotenv()

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 기본 디렉토리 설정
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"

# Apple Silicon MPS 지원 확인
def check_device_support() -> str:
    """최적 디바이스 선택"""
    if torch.backends.mps.is_available():
        logger.info("✅ Apple Silicon MPS 가속 사용 가능")
        return "mps"
    elif torch.cuda.is_available():
        logger.info("✅ CUDA 가속 사용 가능")
        return "cuda"
    else:
        logger.warning("⚠️ CPU 모드로 실행 (가속 없음)")
        return "cpu"

DEVICE = check_device_support()

# 오디오 설정 (Apple Silicon 최적화)
AUDIO_SETTINGS: Dict[str, Any] = {
    "sample_rate": 16000,  # STT 모델 표준
    "chunk_duration": 2.0,  # 2초 청크 (실시간 처리 최적화)
    "channels": 1,  # 모노 (화자 분리 모델 요구사항)
    "device": None,  # 시스템 기본 마이크
    "format": "float32",  # 고품질 오디오
    "buffer_size": 1024,  # 버퍼 크기 (지연 최소화)
    "silence_threshold": 0.01,  # 무음 감지 임계값
    "min_speech_duration": 0.5,  # 최소 발화 길이
    "min_silence_duration": 0.3,  # 최소 무음 길이
    "noise_gate": -30,  # 노이즈 게이트 (dB)
    "auto_gain_control": True,  # 자동 볼륨 조절
}

# Whisper STT 설정 (Apple Silicon 최적화)
WHISPER_SETTINGS: Dict[str, Any] = {
    "model_size": "base",  # base 모델 (성능/속도 균형)
    "device": "mps" if DEVICE == "mps" else "cpu",
    "compute_type": "float32",  # MPS에서 안정적
    "language": "ko",  # 한국어
    "beam_size": 5,  # 빔 서치 크기
    "best_of": 5,  # 최적 결과 수
    "temperature": 0.0,  # 결정론적 출력
    "condition_on_previous_text": True,  # 문맥 이용
    "initial_prompt": "안녕하세요. 회의를 시작하겠습니다.",  # 한국어 프롬프트
    "vad_filter": True,  # VAD 필터 활성화
    "vad_parameters": {
        "min_silence_duration_ms": 300,  # 짧은 무음 허용
        "speech_pad_ms": 100,  # 발화 패딩
        "threshold": 0.5,  # VAD 임계값
    },
    "word_timestamps": True,  # 단어별 타임스탬프
    "hallucination_silence_threshold": 2.0,  # 환각 방지
}

# Diart 화자 분리 설정 (Apple Silicon 최적화)
DIART_SETTINGS: Dict[str, Any] = {
    "duration": 5.0,  # 세그먼트 길이
    "step": 0.5,  # 스텝 크기 (겹침)
    "latency": 0.5,  # 지연 시간
    "tau_active": 0.6,  # 활성 임계값 (더 엄격)
    "rho_update": 0.3,  # 업데이트 임계값
    "delta_new": 0.6,  # 신규 화자 임계값
    "gamma": 3.0,  # 가중치 파라미터
    "beta": 10.0,  # 베타 파라미터
    "max_speakers": 10,  # 최대 화자 수
    "device": DEVICE,
    "batch_size": 32,  # 배치 크기
    "use_auth_token": os.getenv("HUGGINGFACE_TOKEN"),  # HF 토큰
}

# Google Gemma-3-270M 설정 (Apple Silicon MPS 최적화)
GEMMA_SETTINGS: Dict[str, Any] = {
    "model_name": "google/gemma-3-270m",  # 270M 파라미터 모델
    "device": DEVICE,
    "torch_dtype": "float16" if DEVICE in ["mps", "cuda"] else "float32",
    "load_in_8bit": False,  # MPS에서는 8bit 미지원
    "load_in_4bit": False,  # MPS에서는 4bit 미지원
    "trust_remote_code": True,
    "use_fast_tokenizer": True,

    # 생성 파라미터 (평가용)
    "max_new_tokens": 150,  # 평가 응답 길이
    "temperature": 0.3,  # 낮은 온도 (일관성)
    "top_p": 0.9,  # 토큰 필터링
    "top_k": 50,  # 상위 K 토큰
    "do_sample": True,
    "pad_token_id": 0,
    "eos_token_id": 1,

    # 요약용 파라미터
    "max_summary_tokens": 400,
    "summary_temperature": 0.7,

    # 시스템 프롬프트
    "system_prompt": """당신은 전문적인 회의 평가 AI입니다.
다음 기준으로 발언을 평가하세요:
1. 주제일치성 (0-10): 회의 주제와의 관련성
2. 신규성 (0-10): 새로운 정보나 관점 제공 정도
3. 기여도: 회의 진행에 대한 기여 정도

평가는 객관적이고 건설적이어야 하며, JSON 형식으로 응답하세요.""",

    # 메모리 최적화 (Apple Silicon)
    "gradient_checkpointing": True,
    "use_cache": True,
    "low_cpu_mem_usage": True,
}

# FastAPI 웹 인터페이스 설정
WEB_SETTINGS: Dict[str, Any] = {
    "host": "localhost",
    "port": 8000,
    "debug": False,
    "reload": False,  # 프로덕션에서는 False
    "workers": 1,  # 단일 워커 (메모리 절약)
    "log_level": "info",
    "cors_origins": ["*"],  # CORS 허용
    "websocket_ping_interval": 20,
    "websocket_ping_timeout": 10,
    "max_message_size": 16 * 1024 * 1024,  # 16MB
}

# 저장소 설정
STORAGE_SETTINGS: Dict[str, Any] = {
    "transcripts_dir": OUTPUT_DIR / "transcripts",
    "summaries_dir": OUTPUT_DIR / "summaries",
    "evaluations_dir": OUTPUT_DIR / "evaluations",
    "reports_dir": OUTPUT_DIR / "reports",
    "audio_dir": DATA_DIR / "audio",
    "temp_dir": OUTPUT_DIR / "temp",
    "models_cache_dir": MODELS_DIR,
    "backup_dir": OUTPUT_DIR / "backup",

    # 파일 보관 정책
    "max_file_age_days": 30,  # 30일 후 자동 삭제
    "max_storage_size_gb": 10,  # 최대 10GB
    "auto_cleanup": True,
}

# 성능 설정 (MacBook Air M1 16GB 최적화)
PERFORMANCE_SETTINGS: Dict[str, Any] = {
    "max_concurrent_requests": 4,  # 동시 요청 제한
    "audio_buffer_seconds": 30,  # 오디오 버퍼
    "model_cache_size": "2GB",  # 모델 캐시
    "memory_limit_percent": 80,  # 메모리 사용 제한
    "cpu_threads": 4,  # CPU 스레드 수
    "batch_processing": True,
    "lazy_loading": True,  # 지연 로딩
    "memory_monitoring": True,  # 메모리 모니터링
}

# 평가 기준 설정
EVALUATION_SETTINGS: Dict[str, Any] = {
    "topic_relevance_weight": 0.4,  # 주제일치성 가중치
    "novelty_weight": 0.3,  # 신규성 가중치
    "contribution_weight": 0.3,  # 기여도 가중치
    "min_sentence_length": 10,  # 최소 문장 길이
    "max_sentence_length": 500,  # 최대 문장 길이
    "evaluation_interval": 1.0,  # 평가 간격 (초)
    "batch_size": 5,  # 배치 평가 크기
}

# 환경 변수 설정
ENV_SETTINGS: Dict[str, Any] = {
    "huggingface_token": os.getenv("HUGGINGFACE_TOKEN", ""),
    "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
    "model_cache_dir": os.getenv("MODEL_CACHE_DIR", str(MODELS_DIR)),
    "temp_dir": os.getenv("TEMP_DIR", str(OUTPUT_DIR / "temp")),
    "log_level": os.getenv("LOG_LEVEL", "INFO"),
    "debug": os.getenv("DEBUG", "False").lower() == "true",
    "max_memory_gb": int(os.getenv("MAX_MEMORY_GB", "12")),  # 16GB 시스템에서 12GB 사용
}

# 디버그 설정
DEBUG_SETTINGS: Dict[str, Any] = {
    "enable_profiling": ENV_SETTINGS["debug"],
    "save_audio_chunks": ENV_SETTINGS["debug"],
    "verbose_logging": ENV_SETTINGS["debug"],
    "benchmark_mode": False,
    "test_mode": False,
}

def create_directories():
    """필요한 디렉토리 생성"""
    directories = [
        DATA_DIR,
        OUTPUT_DIR,
        MODELS_DIR,
        *STORAGE_SETTINGS.values()
    ]

    for directory in directories:
        if isinstance(directory, Path):
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"디렉토리 생성/확인: {directory}")

def validate_settings() -> bool:
    """설정 유효성 검사"""
    try:
        # 토큰 확인
        if not ENV_SETTINGS["huggingface_token"]:
            logger.warning("⚠️ HuggingFace 토큰이 설정되지 않았습니다.")

        # 메모리 확인
        import psutil
        total_memory_gb = psutil.virtual_memory().total / (1024**3)
        if total_memory_gb < 8:
            logger.warning(f"⚠️ 메모리 부족: {total_memory_gb:.1f}GB (최소 8GB 권장)")

        # 디바이스 확인
        if DEVICE == "mps":
            logger.info("✅ Apple Silicon MPS 가속 설정 완료")
        elif DEVICE == "cpu":
            logger.warning("⚠️ CPU 모드: 성능이 제한될 수 있습니다")

        return True

    except Exception as e:
        logger.error(f"❌ 설정 검증 실패: {e}")
        return False

# 초기화 실행
if __name__ == "__main__":
    create_directories()
    validate_settings()
else:
    create_directories()

# 전체 설정을 하나의 딕셔너리로 결합
ALL_SETTINGS = {
    "audio": AUDIO_SETTINGS,
    "whisper": WHISPER_SETTINGS,
    "diart": DIART_SETTINGS,
    "gemma": GEMMA_SETTINGS,
    "web": WEB_SETTINGS,
    "storage": STORAGE_SETTINGS,
    "performance": PERFORMANCE_SETTINGS,
    "evaluation": EVALUATION_SETTINGS,
    "env": ENV_SETTINGS,
    "debug": DEBUG_SETTINGS,
}