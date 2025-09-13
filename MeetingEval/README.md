# MeetingEval - 실시간 회의 평가 시스템

Google Gemma-3-270M 기반의 실시간 회의 평가 시스템입니다. 화자 분리, 음성 인식, 텍스트 평가, 회의 요약을 통합한 종합 솔루션입니다.

## 주요 특징

- **실시간 처리**: 실시간 오디오 스트림 처리 및 평가
- **고성능 LLM**: Google Gemma-3-270M 모델 기반 평가 및 요약
- **화자 분리**: Diart를 활용한 정확한 화자 분리
- **M1 Mac 지원**: Apple Silicon MPS 가속 지원
- **모듈화 아키텍처**: 서비스 레이어 기반의 유연한 구조

## 시스템 요구사항

### 하드웨어
- **권장**: Apple Silicon Mac (M1/M2/M3) - 16GB RAM 이상
- **최소**: Intel/AMD Mac - 16GB RAM 이상
- **저장공간**: 10GB 이상 (모델 캐시 포함)

### 소프트웨어
- Python 3.9+
- macOS 12.0+
- ffmpeg (오디오 처리용)

## 설치 방법

### 1. 저장소 클론
```bash
git clone <repository-url>
cd MeetingEval
```

### 2. Conda 환경 설정 (권장)
```bash
# Conda 환경 생성
conda env create -f environment.yml
conda activate meetingeval
```

### 3. pip 설치 (대안)
```bash
# 의존성 설치
pip install -r requirements.txt
```

### 4. 추가 설정
```bash
# HuggingFace 토큰 설정 (선택사항, Gemma 다운로드용)
echo "HUGGINGFACE_TOKEN=your_token_here" > .env
```

## 사용 방법

### 기본 실행
```bash
cd MeetingEval
python -m src.app
```

### 사용 가능한 명령어

| 명령어 | 설명 |
|--------|------|
| `start_realtime` | 실시간 회의 평가 시작 |
| `stop_realtime` | 실시간 회의 평가 중지 |
| `process_file` | 오디오 파일 처리 |
| `summary` | 회의 요약 생성 |
| `stats` | 통계 정보 표시 |
| `exit` | 프로그램 종료 |

### 실시간 회의 평가

1. **회의 시작**:
   ```
   명령어: start_realtime
   회의 주제 입력: 프로젝트 계획 수립
   참가자 수 입력: 4
   ```

2. **실시간 평가**: 마이크를 통해 실시간으로 발언이 평가됩니다.

3. **회의 종료**:
   ```
   명령어: stop_realtime
   ```

4. **요약 생성**:
   ```
   명령어: summary
   ```

### 파일 기반 처리

1. **오디오 파일 준비**: WAV 또는 MP3 형식의 회의 녹음 파일
2. **파일 처리**:
   ```
   명령어: process_file
   파일 경로 입력: /path/to/meeting.wav
   ```
3. **결과 확인**: evaluation/ 폴더에 평가 결과가 저장됩니다.

## Google Gemma-3-270M 모델

### 모델 특징
- **파라미터**: 270M (메모리 효율적)
- **언어**: 다국어 지원 (한국어 포함)
- **최적화**: Apple Silicon MPS 지원
- **메모리 사용량**: ~500MB (float16)

### 모델 로드 및 추론
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# MPS 디바이스 설정
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Gemma-3-270M 로드
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m")
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-3-270m",
    torch_dtype=torch.float16,
    device_map="auto"
).to(device)

# 평가 프롬프트
prompt = f"""
회의 주제: {topic}
발언: {text}
화자 ID: {speaker_id}

위 발언을 다음 기준으로 평가해주세요:
1. 주제 일치성 (0-10): 발언이 회의 주제와 얼마나 관련이 있는지
2. 신규성 (0-10): 발언이 새로운 정보나 관점을 제공하는지

결과를 JSON 형식으로 출력하세요:
{{"topic_relevance": <숫자>, "novelty": <숫자>}}

평가:"""

# 추론
inputs = tokenizer(prompt, return_tensors="pt").to(device)
outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.7)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## 아키텍처

```
MeetingEval/
├── src/
│   ├── app.py              # 메인 애플리케이션 (실시간 처리 중심)
│   ├── config/
│   │   └── settings.py     # Gemma 모델 설정 포함
│   ├── llm/
│   │   ├── evaluator.py    # Gemma 기반 평가 모듈
│   │   └── summarizer.py   # Gemma 기반 요약 모듈
│   ├── stt/
│   │   ├── diart_processor.py   # 화자 분리
│   │   └── whisper_processor.py # 음성 인식
│   ├── audio/
│   │   ├── audio_stream.py      # 실시간 오디오 스트림
│   │   └── audio_processor.py   # 오디오 전처리
│   ├── interface/
│   │   └── terminal_ui.py       # 터미널 인터페이스
│   └── services/
│       ├── diart_service.py     # Diart 서비스 레이어
│       └── llm_service.py       # LLM 서비스 레이어
├── data/                  # 오디오 파일 저장
├── output/               # 결과 저장
│   ├── evaluations/      # 평가 결과
│   ├── summaries/        # 요약 결과
│   └── transcripts/      # 변환문
├── models/               # Gemma 모델 캐시
└── requirements.txt      # 의존성
```

## 성능 최적화

### M1 Mac 최적화
- **MPS 가속**: Apple Silicon GPU 활용
- **메모리 최적화**: float16 사용
- **배치 처리**: 효율적인 오디오 청크 처리

### 실시간 성능
- **평가 시간**: 0.5-1초 내 완료
- **메모리 사용량**: ~2GB (모델 로드 시)
- **CPU 사용량**: 실시간 처리 시 20-30%

## 문제 해결

### 모델 다운로드 실패
```bash
# HuggingFace 토큰 설정
export HUGGINGFACE_TOKEN=your_token_here

# 또는 .env 파일에 추가
echo "HUGGINGFACE_TOKEN=your_token_here" > .env
```

### MPS 지원 확인
```python
import torch
print(torch.backends.mps.is_available())  # True여야 함
```

### 메모리 부족
- 모델을 CPU로 강제 설정:
```python
# settings.py에서
LLM_SETTINGS["device"] = "cpu"
```

### 오디오 장치 문제
```bash
# 사용 가능한 오디오 장치 확인
python -c "import sounddevice as sd; print(sd.query_devices())"
```

## 라이선스

MIT License

## 기여

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 연락처

- **이메일**: team@meetingeval.com
- **GitHub Issues**: 버그 리포트 및 기능 요청