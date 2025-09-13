# Bllossom Korean Llama CoreML Conversion

M1 MacBook Air 16GB에 최적화된 Bllossom llama-3.2-Korean-Bllossom-AICA-5B 모델의 CoreML 변환 도구입니다.

## 시스템 요구사항

- **하드웨어**: Apple Silicon M1/M2 (M1 MacBook Air 16GB 테스트됨)
- **OS**: macOS 13.0 이상
- **메모리**: 16GB RAM (변환 중 ~15-18GB 사용)
- **저장공간**: ~20GB (원본 모델 + 변환된 모델)

## 설치

1. 가상환경 생성 (권장):
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
```

2. 의존성 설치:
```bash
pip install -r requirements.txt
```

## 사용법

### 1. 모델 변환

```bash
python convert_model.py
```
1. cd CoreML
2. pip install -r requirements.txt
3. python convert_model.py (변환, 30-60분 소요)
4. python inference_example.py (추론 테스트)


**변환 과정:**
- Hugging Face에서 Bllossom 모델 다운로드
- PyTorch → TorchScript → CoreML 변환
- M1 최적화 (quantization, compute units)
- 변환된 모델을 `./coreml_models/` 에 저장

**예상 소요 시간:** 30-60분 (네트워크 속도에 따라)

### 2. 추론 실행

```bash
python inference_example.py
```

**기능:**
- 대화형 텍스트 생성
- 성능 벤치마크
- M1 최적화된 실시간 추론

## 성능 예상치

**M1 MacBook Air 16GB 기준:**
- 모델 로딩: ~10-15초
- 추론 속도: ~5-15 tokens/sec
- 메모리 사용: ~8-12GB
- 전력 효율: 높음 (Apple Neural Engine 활용)

## 최적화 설정

### convert_model.py 주요 파라미터:
- `quantize=True`: 모델 크기 감소 (Int4 quantization)
- `max_length=512`: 컨텍스트 길이 (메모리 vs 성능 트레이드오프)
- `compute_units=CPU_AND_GPU`: M1의 CPU, GPU, ANE 활용

### 메모리 절약 팁:
1. 변환 중 다른 앱 종료
2. `max_length` 값 조정 (256-1024)
3. 스왑 메모리 확인

## 문제 해결

### 일반적인 오류:

1. **메모리 부족 오류**:
   ```
   Solution: 다른 앱 종료, max_length 감소
   ```

2. **모델 다운로드 실패**:
   ```
   Solution: 인터넷 연결 확인, Hugging Face 토큰 설정
   ```

3. **CoreML 변환 오류**:
   ```
   Solution: coremltools 버전 확인, macOS 버전 확인
   ```

### 디버깅 모드:
```python
# convert_model.py에서 디버그 정보 활성화
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 파일 구조

```
CoreML/
├── convert_model.py      # 모델 변환 스크립트
├── inference_example.py  # 추론 예제
├── requirements.txt      # 의존성 목록
├── README.md            # 이 파일
└── coreml_models/       # 변환된 모델 저장소 (자동 생성)
    ├── bllossom_korean_5b.mlpackage
    ├── tokenizer/
    └── model_info.txt
```

## 고급 사용법

### 배치 처리:
```python
# inference_example.py 수정하여 배치 처리 구현
prompts = ["프롬프트1", "프롬프트2", ...]
for prompt in prompts:
    result = inference.generate_text(prompt)
```

### 성능 튜닝:
```python
# 더 빠른 추론을 위한 설정
inference.generate_text(
    prompt, 
    max_length=256,  # 더 짧은 컨텍스트
    temperature=0.0  # 그리디 디코딩
)
```

## 라이선스

Bllossom 모델의 라이선스를 따릅니다. 상업적 사용 가능합니다.

## 기여

버그 리포트나 개선 제안은 이슈로 등록해주세요.