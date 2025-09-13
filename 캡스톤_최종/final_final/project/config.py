# HTTP API 설정
API_HOST = "localhost"
API_PORT = 5001

# 엔드포인트 설정
ENDPOINT_TRANSCRIPTION = "/api/transcription"
ENDPOINT_EVALUATION = "/api/evaluation"
ENDPOINT_CONTROL = "/api/control"
ENDPOINT_SUMMARY = "/api/summary"

# 웹 인터페이스 설정
WEB_HOST = "0.0.0.0"
WEB_PORT = 5002

# 오디오 설정
SAMPLE_RATE = 16000
CHUNK_DURATION = 5.0
STEP_DURATION = 0.5

# LLM 설정
LLM_MODEL = "Qwen/Qwen3-1.7B"
MAX_TOKENS = 150
TEMPERATURE = 0.3 