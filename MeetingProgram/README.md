# 🎯 MeetingProgram

**실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)**

Apple Silicon MacBook Air M1 16GB 환경에 최적화된 AI 기반 회의 분석 도구입니다.

## ✨ 주요 기능

- 🎤 **실시간 음성 인식**: Whisper + Diart 화자 분리
- 🧠 **LLM 기반 평가**: Google Gemma-3-270M으로 주제일치성, 신규성, 기여도 분석
- 🌐 **실시간 웹 대시보드**: FastAPI + WebSocket 기반
- 📊 **자동 보고서 생성**: JSON, HTML, PDF 형식
- ⚡ **Apple Silicon 최적화**: MPS 가속 지원
- 🔧 **통합 환경**: 단일 conda 환경으로 간편 설치

## 🚀 설치 방법

### 1. 환경 요구사항

- **OS**: macOS (Apple Silicon 권장)
- **RAM**: 16GB 이상
- **Python**: 3.11
- **Conda**: Anaconda 또는 Miniconda

### 2. 저장소 클론

```bash
git clone <repository-url>
cd MeetingProgram
```

### 3. Conda 환경 생성

```bash
# 환경 생성 및 활성화
conda env create -f environment.yml
conda activate meetingprogram
```

### 4. 추가 설정 (선택사항)

```bash
# HuggingFace 토큰 설정 (모델 다운로드용)
export HUGGINGFACE_TOKEN="your_token_here"

# 개발자 모드 설치
pip install -e .
```

## 🎮 사용 방법

### 1. 시스템 테스트 (처음 실행 시 권장)

```bash
cd MeetingProgram
python test.py
```

### 2. 웹 인터페이스 모드 (메인 실행)

```bash
# 간단한 실행
python start.py

# 또는 직접 실행
cd MeetingProgram
python -c "import sys; sys.path.append('.'); from src.core.app import MeetingProgramApp; import asyncio; asyncio.run(MeetingProgramApp().run())"
```

브라우저에서 `http://localhost:8000` 접속

### 3. 대안 실행 방법들

```bash
# 환경 변수 설정 후 실행
PYTHONPATH=/Users/seungjaejeon/workspace/캡스톤/MeetingProgram python start.py

# 또는 sys.path 사용
python -c "import sys, os; sys.path.insert(0, os.getcwd()); exec(open('start.py').read())"
```

### Python API

```python
from src.core.session_manager import SessionManager
from src.llm.evaluator import GemmaEvaluator

# 평가기 초기화
evaluator = GemmaEvaluator()
evaluator.initialize("AI 기술 발전 방향")

# 발언 평가
result = await evaluator.evaluate_statement_async(
    "AI 기술의 발전으로 업무 효율성이 크게 향상될 것 같습니다.",
    "speaker_1"
)

print(f"주제일치성: {result.topic_relevance:.1f}/10")
print(f"신규성: {result.novelty:.1f}/10")
```

## 📁 프로젝트 구조

```
MeetingProgram/
├── src/
│   ├── audio/           # 오디오 처리
│   │   └── audio_processor.py
│   ├── stt/             # 음성 인식
│   │   ├── whisper_processor.py
│   │   └── diart_processor.py
│   ├── llm/             # LLM 평가
│   │   ├── model_loader.py
│   │   └── evaluator.py
│   ├── core/            # 핵심 로직
│   │   ├── app.py
│   │   └── session_manager.py
│   ├── api/             # 웹 인터페이스
│   │   └── web_app.py
│   ├── config/          # 설정
│   │   └── settings.py
│   └── utils/           # 유틸리티
│       └── report_generator.py
├── data/                # 테스트 오디오 파일
├── output/              # 결과 저장
├── models/              # 모델 캐시
├── environment.yml      # Conda 환경
├── requirements.txt     # pip 의존성
└── README.md
```

## 🔧 평가 기준

### 주제일치성 (0-10점)
회의 주제와 발언 내용의 관련성을 평가합니다.
- **0-3점**: 주제와 무관한 내용
- **4-6점**: 부분적으로 관련된 내용
- **7-10점**: 주제와 직접적으로 관련된 내용

### 신규성 (0-10점)
이전 발언들과 비교하여 새로운 정보 제공 정도를 평가합니다.
- **0-3점**: 이미 언급된 내용의 반복
- **4-6점**: 부분적으로 새로운 관점
- **7-10점**: 완전히 새로운 정보나 관점

### 기여도 (%)
전체 회의에서 해당 화자의 발화 비율을 계산합니다.

## 📊 웹 대시보드

실시간 웹 인터페이스는 다음 기능을 제공합니다:

- 📈 **실시간 통계**: 발언 수, 화자 수, 평균 점수
- 🎤 **실시간 발언 피드**: 음성 인식 결과 실시간 표시
- 📊 **화자별 통계 테이블**: 개별 화자 성과 분석
- ⚙️ **회의 제어**: 시작/중지/보고서 생성

## 🛠️ 고급 설정

### 모델 설정 변경

`src/config/settings.py`에서 설정 조정:

```python
GEMMA_SETTINGS = {
    "model_name": "google/gemma-3-270m",  # 다른 모델로 변경 가능
    "temperature": 0.3,  # 생성 온도 조절
    "max_new_tokens": 150,  # 응답 길이 제한
}
```

### 오디오 설정

```python
AUDIO_SETTINGS = {
    "sample_rate": 16000,  # 샘플링 레이트
    "chunk_duration": 2.0,  # 처리 청크 길이
    "silence_threshold": 0.01,  # 무음 감지 임계값
}
```

## 🐛 문제 해결

### 모델 로딩 실패

```bash
# 모델 캐시 정리
rm -rf models/
rm -rf ~/.cache/huggingface/

# 환경 재설치
conda env remove -n meetingprogram
conda env create -f environment.yml
```

### 메모리 부족

`src/config/settings.py`에서 메모리 설정 조정:

```python
PERFORMANCE_SETTINGS = {
    "memory_limit_percent": 70,  # 메모리 사용량 제한
    "max_concurrent_requests": 2,  # 동시 요청 수 감소
}
```

### 오디오 장치 문제

```bash
# 사용 가능한 오디오 장치 확인
python -c "import sounddevice as sd; print(sd.query_devices())"
```

## 📈 성능 최적화

### Apple Silicon MPS 활용
- 자동으로 MPS 가속을 감지하고 활용
- Whisper는 CPU 모드 사용 (호환성)
- Gemma-3-270M은 MPS 가속 활용

### 메모리 최적화
- 16비트 정밀도 사용
- 모델 캐시 관리
- 배치 처리 최적화

## 🤝 기여하기

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a Pull Request

## 📝 라이선스

이 프로젝트는 교육 및 연구 목적으로 제작되었습니다.

## 🔗 관련 프로젝트

- [Google Gemma](https://ai.google.dev/gemma)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Diart](https://github.com/juanmc2005/diart)
- [FastAPI](https://fastapi.tiangolo.com/)

## 📞 지원

문제가 발생하면 다음을 확인해주세요:

1. **시스템 요구사항**: macOS, 16GB RAM, Python 3.11
2. **환경 설정**: `conda activate meetingprogram`
3. **모델 다운로드**: HuggingFace 토큰 설정
4. **로그 확인**: `meetingprogram.log` 파일

---

**🤖 Made with Google Gemma-3-270M and Apple Silicon MPS**

더 스마트한 회의를 위한 AI 도구입니다!