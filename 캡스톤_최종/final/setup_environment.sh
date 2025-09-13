#!/bin/bash

# 🔧 Environment Setup for Premium Meeting System
# OpenMP 및 기타 환경 변수 설정

echo "🔧 환경 변수 설정 중..."

# OpenMP 중복 라이브러리 문제 해결
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

# PyTorch 성능 최적화
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# CUDA 메모리 최적화 (CUDA 사용 시)
export CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Python 버퍼링 비활성화 (실시간 로그용)
export PYTHONUNBUFFERED=1

# Rich 출력 최적화
export FORCE_COLOR=1
export COLUMNS=80

echo "✅ 환경 변수 설정 완료"
echo "   KMP_DUPLICATE_LIB_OK=$KMP_DUPLICATE_LIB_OK"
echo "   OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "   MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo "   PYTHONUNBUFFERED=$PYTHONUNBUFFERED"

# 이 스크립트를 source로 실행하라는 안내
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo ""
    echo "💡 이 스크립트는 다음과 같이 실행하세요:"
    echo "   source setup_environment.sh"
    echo "   또는"
    echo "   . setup_environment.sh"
fi