"""
모델 로더 모듈
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_model():
    """모델과 토크나이저를 로드합니다."""
    try:
        model_name = "Bllossom/llama-3.2-Korean-Bllossom-3B"
        
        logger.info("모델 로딩 중...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto"
        )
        model.eval()
        
        logger.info("토크나이저 로딩 중...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"모델 로드 실패: {str(e)}")
        raise

if __name__ == "__main__":
    model, tokenizer = load_model() 