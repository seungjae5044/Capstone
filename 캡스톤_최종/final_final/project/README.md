# 실시간 회의 평가 시스템

AI 기반 실시간 회의 참여도 및 품질 평가 시스템입니다.

## 🚀 주요 기능

- **실시간 음성 변환**: Diart + Faster Whisper를 사용한 화자 분리 및 음성-텍스트 변환
- **AI 평가**: LLM을 활용한 문장별 주제일치성 및 신규성 평가
- **실시간 통계**: 화자별 평균 점수 및 기여도 측정
- **웹 인터페이스**: 실시간 대시보드 및 회의 제어
- **회의 요약**: 회의 종료 후 AI 기반 요약 생성

## 🏗️ 시스템 구조

```
┌─────────────────┐    HTTP API    ┌─────────────────┐
│  Diart Processor│ ──────────────▶│   API Server    │
│  (음성 처리)     │                │   (중앙 서버)   │
└─────────────────┘                └─────────────────┘
                                           │
                                           │ HTTP API
                                           ▼
┌─────────────────┐                ┌─────────────────┐
│  LLM Evaluator  │ ◀──────────────│ Web Interface   │
│  (평가 처리)     │                │  (웹 대시보드)   │
└─────────────────┘                └─────────────────┘
```

## 📋 요구사항

### 하드웨어
- MacBook Air Apple Silicon (16GB RAM 권장)
- 마이크 (내장 또는 외장)

### 소프트웨어
- Python 3.8+
- Conda/Miniconda
- 각 환경별 패키지 (requirements 파일 참조)

## 🛠️ 설치 및 설정

### 1. 환경 설정

각 conda 환경에 필요한 패키지를 설치합니다:

```bash
# diart 환경
conda activate diart
pip install -r requirements_diart.txt

# llm 환경
conda activate llm
pip install -r requirements_llm.txt

# interface 환경
conda activate interface
pip install -r requirements_interface.txt
```

### 2. 모델 다운로드

LLM 모델이 자동으로 다운로드됩니다 (Qwen/Qwen3-1.7B).

## 🚀 실행 방법

### 방법 1: 자동 실행 (권장)

```bash
cd project
python run_system.py
```

### 방법 2: 수동 실행

각 프로세스를 별도 터미널에서 실행:

```bash
# 터미널 1: API 서버
conda activate interface
cd project
python api_server.py

# 터미널 2: 웹 인터페이스
conda activate interface
cd project
python web_interface.py

# 터미널 3: LLM 평가기
conda activate llm
cd project
python llm_evaluator.py

# 터미널 4: Diart 프로세서
conda activate diart
cd project
python diart_processor.py
```

## 📖 사용법

1. **시스템 시작**
   - `python run_system.py` 실행
   - 모든 프로세스가 자동으로 시작됩니다

2. **웹 인터페이스 접속**
   - 브라우저에서 `http://localhost:5000` 접속

3. **회의 시작**
   - 회의 주제 입력
   - 참가자 수 설정 (1-10명)
   - "회의 시작" 버튼 클릭

4. **실시간 모니터링**
   - 실시간 음성 변환 확인
   - 화자별 평가 점수 확인
   - 참가자 통계 확인

5. **회의 종료**
   - "회의 종료" 버튼 클릭
   - AI 기반 회의 요약 생성

## 📊 평가 지표

### 주제일치성 (1-10점)
- 해당 문장이 회의 주제와 얼마나 관련있는지 평가
- 높은 점수: 주제와 직접 관련된 발언
- 낮은 점수: 주제와 무관한 발언

### 신규성 (1-10점)
- 해당 문장이 그동안 회의에서 언급되지 않은 새로운 내용인지 평가
- 높은 점수: 새로운 아이디어나 정보
- 낮은 점수: 반복되는 내용

### 기여도 (%)
- 각 참가자의 전체 발언 비율
- 발언 횟수 / 전체 발언 수 × 100

## 🔧 설정 파일

### config.py
- API 서버 설정
- 오디오 처리 설정
- LLM 모델 설정

### 주요 설정값
```python
API_HOST = "localhost"
API_PORT = 5001
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000
LLM_MODEL = "Qwen/Qwen3-1.7B"
```

## 🐛 문제 해결

### 일반적인 문제

1. **마이크 권한 오류**
   - 시스템 환경설정 > 보안 및 개인정보보호 > 마이크 권한 확인

2. **포트 충돌**
   - 5000, 5001 포트가 사용 중인지 확인
   - `lsof -i :5000` 또는 `lsof -i :5001`로 확인

3. **Conda 환경 오류**
   - 각 환경이 올바르게 활성화되었는지 확인
   - `conda env list`로 환경 목록 확인

4. **모델 다운로드 실패**
   - 인터넷 연결 확인
   - 충분한 디스크 공간 확인

### 로그 확인

각 프로세스의 로그를 확인하여 문제 진단:

```bash
# API 서버 로그
tail -f api_server.log

# 웹 인터페이스 로그
tail -f web_interface.log
```

## 📁 파일 구조

```
project/
├── config.py              # 설정 파일
├── api_server.py          # 중앙 API 서버
├── diart_processor.py     # 음성 처리 프로세스
├── llm_evaluator.py       # LLM 평가 프로세스
├── web_interface.py       # 웹 인터페이스
├── run_system.py          # 전체 시스템 실행 스크립트
├── requirements_*.txt     # 환경별 패키지 목록
├── templates/
│   └── index.html         # 웹 인터페이스 템플릿
└── README.md              # 이 파일
```

## 🤝 기여하기

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 📞 지원

문제가 발생하거나 질문이 있으시면 이슈를 생성해주세요. 