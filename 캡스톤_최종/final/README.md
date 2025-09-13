# 🎤 Premium Meeting Evaluation System

새롭게 업그레이드된 프리미엄 회의 발언 평가 시스템입니다.

## ✨ 주요 특징

### 🔥 Premium Diart Processor
- **Rich UI**: 아름다운 실시간 터미널 인터페이스
- **안정적인 마이크 처리**: 향상된 에러 복구 및 자동 설정
- **실시간 화자 통계**: 발언 횟수, 시간 등 실시간 분석
- **Redis 통신 통합**: 완벽한 메시지 큐 시스템

### 🧠 LLM 평가 엔진
- **주제일치성 평가**: 1-10점 스케일
- **신규성 평가**: 중복 발언 감지 및 평가
- **실시간 평가**: 즉시 피드백 제공

### 📊 실시간 모니터링
- **실시간 UI**: 평가 결과 실시간 표시
- **화자별 통계**: 개별 화자 성과 분석
- **평균 점수**: 전체 회의 품질 지표

## 🚀 빠른 시작

### 1. 시스템 테스트
```bash
cd final
python test_premium_system.py
```

### 2. 전체 시스템 시작
```bash
./start_meeting_system.sh
```

### 3. 개별 컴포넌트 실행
```bash
# Redis 서버 시작
./start_redis.sh

# Premium Diart 프로세서
./launch_diart.sh

# LLM 평가 프로세서  
./launch_llm.sh

# 실시간 모니터
./launch_monitor.sh
```

## 📁 파일 구조

```
final/
├── diart_processor.py           # 🎤 Premium Diart 프로세서
├── enhanced_microphone_utils.py # 🎧 향상된 마이크 유틸리티
├── redis_communication.py      # 🔗 Redis 통신 모듈
├── meeting_evaluator.py        # 🧠 LLM 평가 엔진
├── llm_processor.py            # ⚡ LLM 프로세서
├── realtime_monitor.py         # 📊 실시간 모니터
├── test_premium_system.py      # 🔬 시스템 테스터
├── start_meeting_system.sh     # 🚀 전체 시스템 런처
├── launch_diart.sh            # 🎤 Diart 런처
├── launch_llm.sh              # 🧠 LLM 런처
├── launch_monitor.sh          # 📊 모니터 런처
├── start_redis.sh             # 🔴 Redis 런처
└── requirements.txt           # 📦 의존성 목록
```

## 🔧 시스템 요구사항

### Conda 환경
- `diart`: Diart 화자 분리 환경
- `llm`: LLM 평가 환경

### 필수 라이브러리
```bash
# Diart 환경
conda activate diart
pip install diart pyannote.audio faster-whisper sounddevice rich redis

# LLM 환경  
conda activate llm
pip install transformers torch redis rich
```

## 🎯 사용 방법

### 기본 사용법
1. **시스템 테스트**: `python test_premium_system.py`
2. **전체 시작**: `./start_meeting_system.sh`
3. **회의 주제 입력**: 프롬프트에 따라 주제 입력
4. **음성 입력**: 마이크로 발언 시작
5. **실시간 확인**: 모니터에서 평가 결과 확인

### 고급 설정
```bash
# 특정 마이크 사용
python diart_processor.py --source microphone --device 1

# 다른 모델 사용
python diart_processor.py --model medium --speakers 3

# 커스텀 주제
python diart_processor.py --topic "프로젝트 기획 회의"
```

## 🎨 UI 특징

### Premium Diart UI
- **헤더**: 시스템 정보, 런타임, 모델 상태
- **음성 인식**: 최근 발언 실시간 표시
- **화자 통계**: 개별 화자별 발언 분석
- **상태 표시**: 현재 발언자 및 시스템 상태

### 실시간 모니터
- **평가 결과**: 주제일치성/신규성 점수
- **컬러 코딩**: 점수별 시각적 표시
- **통계 정보**: 전체 회의 분석

## 🔍 문제 해결

### 마이크 문제
```bash
# 마이크 진단
python enhanced_microphone_utils.py

# 권한 확인
# 시스템 환경설정 > 보안 및 개인정보보호 > 마이크
```

### Redis 문제
```bash
# Redis 상태 확인
redis-cli ping

# Redis 재시작
./start_redis.sh
```

### 모델 문제
```bash
# 모델 캐시 정리
rm -rf ~/.cache/huggingface/
rm -rf ~/.cache/torch/

# 재설치
pip install --upgrade transformers torch
```

## 📈 성능 최적화

### 시스템 최적화
- **GPU 사용**: CUDA/MPS 자동 감지
- **메모리 관리**: 자동 가비지 컬렉션
- **모델 캐싱**: 빠른 로딩을 위한 캐시

### 권장 설정
- **화자 수**: 2-6명 (자동 감지 권장)
- **모델 크기**: small (균형잡힌 성능)
- **샘플링 레이트**: 16kHz (최적화됨)

## 🎉 새로운 기능

### v2.0 Premium Features
- ✅ Rich UI 기반 실시간 모니터링
- ✅ 향상된 마이크 처리 및 에러 복구
- ✅ 자동 마이크 선택 및 설정
- ✅ 실시간 화자 통계
- ✅ 개선된 Redis 통신
- ✅ 포괄적 시스템 테스트 도구
- ✅ 명령줄 인터페이스 개선

## 💡 팁

1. **첫 실행 전**: `test_premium_system.py`로 시스템 점검
2. **마이크 권한**: macOS에서 터미널 마이크 권한 허용
3. **Redis 서버**: 백그라운드에서 자동 시작됨
4. **성능**: 작은 모델부터 시작해서 점진적 업그레이드
5. **종료**: Ctrl+C로 안전하게 전체 시스템 종료

## 🆘 지원

문제가 발생하면:
1. `test_premium_system.py` 실행
2. 로그 파일 확인 (`*.log`)
3. Redis 상태 확인 (`redis-cli ping`)
4. 마이크 권한 확인

---

🎤 **Premium Meeting Evaluation System v2.0**  
*Beautiful UI, Robust Performance, Intelligent Analysis*