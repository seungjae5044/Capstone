"""
Google Gemma-3-270M 모델 로더
Apple Silicon MacBook Air M1 16GB 최적화
"""
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Tuple, Optional
import gc
import psutil
from pathlib import Path

from src.config.settings import GEMMA_SETTINGS, ENV_SETTINGS, DEVICE

logger = logging.getLogger(__name__)

class GemmaModelLoader:
    """Google Gemma-3-270M 모델 로더 클래스"""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = DEVICE
        self.model_name = GEMMA_SETTINGS["model_name"]
        self.is_loaded = False

        # 메모리 모니터링
        self.initial_memory = self._get_memory_usage()

        logger.info(f"Gemma 모델 로더 초기화 완료 (디바이스: {self.device})")

    def _get_memory_usage(self) -> float:
        """현재 메모리 사용량 반환 (GB)"""
        return psutil.virtual_memory().used / (1024**3)

    def _check_memory_availability(self, required_gb: float = 3.0) -> bool:
        """메모리 가용성 확인"""
        available_gb = psutil.virtual_memory().available / (1024**3)
        logger.info(f"사용 가능한 메모리: {available_gb:.1f}GB, 필요한 메모리: {required_gb:.1f}GB")
        return available_gb >= required_gb

    def _clear_cache(self):
        """메모리 캐시 정리"""
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    def load_model(self, force_reload: bool = False) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """Gemma-3-270M 모델과 토크나이저 로드"""

        if self.is_loaded and not force_reload:
            logger.info("모델이 이미 로드됨")
            return self.model, self.tokenizer

        try:
            # 메모리 확인
            if not self._check_memory_availability():
                raise RuntimeError("메모리 부족으로 모델 로드 불가")

            logger.info(f"Google Gemma-3-270M 모델 로딩 시작: {self.model_name}")

            # 토크나이저 로드
            logger.info("토크나이저 로딩 중...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=GEMMA_SETTINGS["trust_remote_code"],
                use_fast=GEMMA_SETTINGS["use_fast_tokenizer"],
                cache_dir=ENV_SETTINGS["model_cache_dir"]
            )

            # 패딩 토큰 설정
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            logger.info("✅ 토크나이저 로딩 완료")

            # 모델 로드
            logger.info("Gemma-3-270M 모델 로딩 중...")

            # torch dtype 설정
            dtype_map = {
                "float16": torch.float16,
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "auto": "auto"
            }
            torch_dtype = dtype_map.get(GEMMA_SETTINGS["torch_dtype"], torch.float16)

            # 모델 로드 설정
            model_kwargs = {
                "torch_dtype": torch_dtype,
                "trust_remote_code": GEMMA_SETTINGS["trust_remote_code"],
                "low_cpu_mem_usage": GEMMA_SETTINGS["low_cpu_mem_usage"],
                "use_cache": GEMMA_SETTINGS["use_cache"],
                "cache_dir": ENV_SETTINGS["model_cache_dir"],
            }

            # Apple Silicon MPS 최적화
            if self.device == "mps":
                # MPS는 device_map="auto"를 지원하지 않음
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **model_kwargs
                )
                self.model = self.model.to(self.device)

            elif self.device == "cuda":
                model_kwargs["device_map"] = "auto"
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **model_kwargs
                )

            else:  # CPU
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **model_kwargs
                )

            # 모델을 평가 모드로 설정
            self.model.eval()

            # 그래디언트 체크포인팅 (메모리 절약)
            if GEMMA_SETTINGS["gradient_checkpointing"]:
                self.model.gradient_checkpointing_enable()

            self.is_loaded = True

            # 메모리 사용량 확인
            current_memory = self._get_memory_usage()
            memory_usage = current_memory - self.initial_memory

            logger.info(f"✅ Gemma-3-270M 모델 로딩 완료!")
            logger.info(f"📊 메모리 사용량: {memory_usage:.1f}GB")
            logger.info(f"🔧 디바이스: {self.device}")
            logger.info(f"🎯 모델 크기: 270M 파라미터")

            return self.model, self.tokenizer

        except Exception as e:
            logger.error(f"❌ Gemma 모델 로딩 실패: {e}")
            self._cleanup()
            raise

    def unload_model(self):
        """모델 언로드 및 메모리 해제"""
        logger.info("모델 언로드 중...")

        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        self.is_loaded = False
        self._clear_cache()

        logger.info("✅ 모델 언로드 완료")

    def _cleanup(self):
        """정리 작업"""
        self.unload_model()

    def get_model_info(self) -> dict:
        """모델 정보 반환"""
        if not self.is_loaded:
            return {"status": "not_loaded"}

        try:
            # 모델 파라미터 수 계산
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

            return {
                "status": "loaded",
                "model_name": self.model_name,
                "device": self.device,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "memory_usage_gb": self._get_memory_usage() - self.initial_memory,
                "dtype": str(self.model.dtype) if hasattr(self.model, 'dtype') else "unknown",
                "vocab_size": self.tokenizer.vocab_size if self.tokenizer else "unknown",
            }
        except Exception as e:
            logger.error(f"모델 정보 가져오기 실패: {e}")
            return {"status": "error", "error": str(e)}

    def test_generation(self, test_prompt: str = "안녕하세요") -> str:
        """간단한 생성 테스트"""
        if not self.is_loaded:
            raise RuntimeError("모델이 로드되지 않았습니다")

        try:
            inputs = self.tokenizer(test_prompt, return_tensors="pt")
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response[len(test_prompt):].strip()

        except Exception as e:
            logger.error(f"생성 테스트 실패: {e}")
            return f"테스트 실패: {str(e)}"

# 전역 인스턴스 (싱글톤 패턴)
_global_loader: Optional[GemmaModelLoader] = None

def get_global_model_loader() -> GemmaModelLoader:
    """전역 모델 로더 인스턴스 반환"""
    global _global_loader
    if _global_loader is None:
        _global_loader = GemmaModelLoader()
    return _global_loader

def load_gemma_model(force_reload: bool = False) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """전역 Gemma 모델 로드"""
    loader = get_global_model_loader()
    return loader.load_model(force_reload=force_reload)

def unload_gemma_model():
    """전역 Gemma 모델 언로드"""
    global _global_loader
    if _global_loader is not None:
        _global_loader.unload_model()

if __name__ == "__main__":
    # 테스트 코드
    loader = GemmaModelLoader()
    try:
        model, tokenizer = loader.load_model()
        info = loader.get_model_info()
        print(f"모델 정보: {info}")

        test_result = loader.test_generation("회의에서 중요한 것은")
        print(f"생성 테스트: {test_result}")

    except Exception as e:
        print(f"테스트 실패: {e}")
    finally:
        loader.unload_model()