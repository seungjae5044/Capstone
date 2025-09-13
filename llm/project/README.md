# 🎯 실시간 회의 평가 시스템

LLM을 활용한 On-device 실시간 회의 평가 프로그램입니다.

## ✨ 주요 기능

- 🎤 **실시간 음성 인식**: Whisper + Diart를 활용한 화자 분리 및 텍스트 변환
- 🧠 **LLM 기반 평가**: 주제일치성, 신규성, 기여도를 실시간으로 평가
- 🌐 **웹 대시보드**: 실시간 모니터링 및 시각화
- 📊 **보고서 생성**: 회의 종료 후 자동 PDF/HTML 보고서 생성
- 💻 **On-device 처리**: Apple Silicon MPS 활용 최적화

## 📋 시스템 요구사항

- **OS**: macOS (Apple Silicon 권장)
- **RAM**: 16GB 이상
- **Python**: 3.10
- **Conda**: Anaconda 또는 Miniconda

## 🚀 설치 방법

### 1. Conda 환경 생성

```bash
# Diart 환경 생성
conda env create -f environment_diart.yml

# LLM 환경 생성  
conda env create -f environment_llm.yml
```

### 2. 프로젝트 클론 및 설정

```bash
cd project
```

### 3. 추가 의존성 설치 (필요시)

```bash
# Diart 환경에서
conda activate diart
pip install --upgrade faster-whisper

# LLM 환경에서
conda activate llm
pip install matplotlib seaborn reportlab
```

## 🎮 사용 방법

### 전체 시스템 실행

```bash
# Base 환경에서 실행
python main.py
```

실행 후 화면의 안내에 따라:
1. 회의 주제 입력
2. 참여자 수 설정
3. 음성 입력 모드 선택 (실시간/파일)

### 개별 컴포넌트 테스트

```bash
# Diart 음성 처리만 테스트
conda activate diart
python standalone_diart.py --file ../data1.wav

# LLM 평가만 테스트
conda activate llm  
python standalone_llm.py
```

## 📊 웹 대시보드

시스템 실행 후 브라우저에서 `http://localhost:8000` 접속

- 실시간 음성 인식 결과
- LLM 평가 점수
- 화자별 통계 현황

## 📁 프로젝트 구조

```
project/
├── main.py                 # 메인 컨트롤러
├── communication.py        # 프로세스 간 통신
├── diart_process.py        # 음성 처리 (Diart 환경)
├── llm_process.py          # LLM 평가 (LLM 환경)
├── web_interface.py        # 웹 인터페이스
├── report_generator.py     # 보고서 생성
├── standalone_diart.py     # Diart 독립 실행
├── standalone_llm.py       # LLM 독립 실행
└── reports/                # 생성된 보고서 저장
```

## 🔧 평가 지표

### 1. 주제일치성 (1-10점)
회의 주제와 발언 내용의 관련성 평가

### 2. 신규성 (1-10점)  
이전 발언 대비 새로운 정보 제공 정도

### 3. 기여도 (%)
전체 회의에서 해당 화자의 발화 비율

## 🎨 사용자 정의

### 모델 변경
`llm_process.py`에서 모델명 수정:
```python
model_name = "다른-한국어-모델명"
```

### 평가 기준 조정
`llm_process.py`의 프롬프트 템플릿 수정

### 웹 UI 커스터마이징
`web_interface.py`의 HTML/CSS 수정

## 🐛 문제 해결

### 모델 로딩 실패
```bash
# 캐시 정리
rm -rf ~/.cache/huggingface/
```

### 메모리 부족
- 모델을 더 작은 크기로 변경
- `torch_dtype=torch.float16` 사용

### 음성 인식 오류
```bash
# Diart 환경 재설치
conda env remove -n diart
conda env create -f environment_diart.yml
```

## 📈 성능 최적화

- **Apple Silicon MPS** 자동 활용
- **메모리 효율적 모델 로딩**
- **비동기 프로세스 통신**
- **실시간 스트리밍 최적화**

## 📄 라이선스

이 프로젝트는 교육 및 연구 목적으로 제작되었습니다.

## 🤝 기여하기

버그 리포트나 기능 제안은 Issues에 등록해주세요.

## 📞 지원

문제가 발생하면 다음을 확인해주세요:
1. Conda 환경이 올바르게 설정되었는지
2. 필요한 모든 패키지가 설치되었는지  
3. 시스템 요구사항을 만족하는지

---

**🎯 On-device AI로 더 스마트한 회의를 만들어보세요!** 