# 실시간 회의 평가 시스템

Apple Silicon MacBook Air에 최적화된 실시간 회의 평가 시스템입니다. 이 시스템은 음성 인식, 화자 분리, LLM 기반 평가를 통해 회의의 품질을 실시간으로 분석하고 평가합니다.

## 주요 기능

- 실시간 음성-텍스트 변환 (Whisper)
- 실시간 화자 분리 (Diart)
- LLM 기반 회의 평가
  - 주제 일치성 평가
  - 신규성 평가
  - 발화자별 기여도 분석
- 실시간 시각화 (터미널/웹 인터페이스)
- 회의 요약 및 보고서 생성

## 시스템 요구사항

- macOS (Apple Silicon)
- Python 3.9+
- 16GB RAM 이상
- 마이크 입력 장치

## 설치 방법

1. 저장소 클론:
```bash
git clone [repository-url]
cd Capstone
```

2. 가상환경 생성 및 활성화:
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
```

3. 의존성 설치:
```bash
pip install -r requirements.txt
```

## 사용 방법

1. 터미널 인터페이스 실행:
```bash
python src/interface/terminal_ui.py
```

2. 웹 인터페이스 실행:
```bash
# 백엔드 서버 실행
uvicorn src.interface.web_ui:app --reload

# 프론트엔드 개발 서버 실행 (새 터미널에서)
cd web-ui
npm install
npm run dev
```

## 프로젝트 구조

```
Capstone/
├── src/                    # 소스 코드
│   ├── audio/             # 오디오 처리
│   ├── stt/               # 음성-텍스트 변환
│   ├── llm/               # LLM 평가 및 요약
│   ├── interface/         # UI 구현
│   └── utils/             # 유틸리티 함수
├── tests/                 # 테스트 코드
├── config/                # 설정 파일
└── requirements.txt       # 의존성 관리
```

## 최적화

- Apple Silicon (M1/M2) 최적화
- CoreML 및 Neural Engine 활용
- 실시간 처리 파이프라인 최적화
- 메모리 사용량 최적화

## 라이선스

MIT License

## 기여 방법

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request 