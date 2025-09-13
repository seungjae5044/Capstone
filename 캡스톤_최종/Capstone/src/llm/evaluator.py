"""
회의 평가 모듈 (로컬 LLM 기반)
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
from ..config.settings import LLM_SETTINGS

logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """평가 결과 데이터 클래스"""
    text: str
    speaker_id: int
    topic_relevance: float
    novelty: float
    timestamp: datetime
    contribution_ratio: float = 0.0

class LocalLLMEvaluator:
    """로컬 LLM 기반 회의 평가 클래스"""
    
    def __init__(self):
        """평가기 초기화"""
        self.model = None
        self.tokenizer = None
        self._initialize_model()
        self.evaluation_count = 0
        self.total_topic_relevance = 0.0
        self.total_novelty = 0.0
        self.speaker_stats: Dict[int, Dict[str, float]] = {}
    
    def _initialize_model(self):
        """로컬 LLM 모델 초기화"""
        try:
            logger.info("로컬 LLM 모델 로딩 중...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                "Bllossom/llama-3.2-Korean-Bllossom-AICA-5B",
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                "Bllossom/llama-3.2-Korean-Bllossom-AICA-5B",
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            logger.info("✅ 로컬 LLM 모델 로딩 완료!")
        except Exception as e:
            logger.error(f"❌ 모델 로딩 실패: {str(e)}")
            raise
    
    def evaluate(self, text: str, speaker_id: int, topic: str) -> EvaluationResult:
        """텍스트 평가"""
        try:
            # 프롬프트 생성
            prompt = self._create_evaluation_prompt(text, topic)
            
            # 모델 추론
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # 응답 파싱
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            topic_relevance, novelty = self._parse_evaluation_response(response)
            
            # 통계 업데이트
            self._update_stats(speaker_id, topic_relevance, novelty)
            
            # 평가 결과 생성
            result = EvaluationResult(
                text=text,
                speaker_id=speaker_id,
                topic_relevance=topic_relevance,
                novelty=novelty,
                timestamp=datetime.now(),
                contribution_ratio=self._calculate_contribution_ratio(speaker_id)
            )
            
            return result
            
        except Exception as e:
            logger.error(f"평가 중 오류 발생: {str(e)}")
            # 오류 발생 시 기본값 반환
            return EvaluationResult(
                text=text,
                speaker_id=speaker_id,
                topic_relevance=5.0,
                novelty=5.0,
                timestamp=datetime.now(),
                contribution_ratio=0.0
            )
    
    def _create_evaluation_prompt(self, text: str, topic: str) -> str:
        """평가 프롬프트 생성"""
        return f"""다음은 회의에서의 발언입니다. 주제는 '{topic}'입니다.

발언: {text}

이 발언을 다음 기준으로 평가해주세요:
1. 주제 일치성 (0-10): 발언이 회의 주제와 얼마나 관련이 있는지
2. 신규성 (0-10): 발언이 새로운 정보나 관점을 제공하는지

평가 결과를 다음과 같은 형식으로 작성해주세요:
주제 일치성: [0-10 사이의 숫자]
신규성: [0-10 사이의 숫자]

평가:"""
    
    def _parse_evaluation_response(self, response: str) -> Tuple[float, float]:
        """평가 응답 파싱"""
        try:
            # 응답에서 숫자 추출
            lines = response.split('\n')
            topic_relevance = 5.0
            novelty = 5.0
            
            for line in lines:
                if "주제 일치성:" in line:
                    topic_relevance = float(line.split(":")[1].strip())
                elif "신규성:" in line:
                    novelty = float(line.split(":")[1].strip())
            
            # 값 범위 제한
            topic_relevance = max(0.0, min(10.0, topic_relevance))
            novelty = max(0.0, min(10.0, novelty))
            
            return topic_relevance, novelty
            
        except Exception as e:
            logger.error(f"응답 파싱 중 오류 발생: {str(e)}")
            return 5.0, 5.0
    
    def _update_stats(self, speaker_id: int, topic_relevance: float, novelty: float):
        """화자 통계 업데이트"""
        if speaker_id not in self.speaker_stats:
            self.speaker_stats[speaker_id] = {
                "total_topic_relevance": 0.0,
                "total_novelty": 0.0,
                "count": 0
            }
        
        stats = self.speaker_stats[speaker_id]
        stats["total_topic_relevance"] += topic_relevance
        stats["total_novelty"] += novelty
        stats["count"] += 1
        
        self.evaluation_count += 1
        self.total_topic_relevance += topic_relevance
        self.total_novelty += novelty
    
    def _calculate_contribution_ratio(self, speaker_id: int) -> float:
        """화자 기여도 계산"""
        if not self.speaker_stats or speaker_id not in self.speaker_stats:
            return 0.0
        
        speaker_count = self.speaker_stats[speaker_id]["count"]
        return speaker_count / self.evaluation_count if self.evaluation_count > 0 else 0.0
    
    def get_speaker_stats(self) -> Dict[int, Dict[str, float]]:
        """화자별 통계 반환"""
        stats = {}
        for speaker_id, data in self.speaker_stats.items():
            count = data["count"]
            if count > 0:
                stats[speaker_id] = {
                    "avg_topic_relevance": data["total_topic_relevance"] / count,
                    "avg_novelty": data["total_novelty"] / count,
                    "contribution_ratio": self._calculate_contribution_ratio(speaker_id)
                }
        return stats
    
    def get_performance_stats(self) -> Dict[str, float]:
        """성능 통계 반환"""
        if self.evaluation_count == 0:
            return {
                "avg_topic_relevance": 0.0,
                "avg_novelty": 0.0,
                "total_evaluations": 0
            }
        
        return {
            "avg_topic_relevance": self.total_topic_relevance / self.evaluation_count,
            "avg_novelty": self.total_novelty / self.evaluation_count,
            "total_evaluations": self.evaluation_count
        } 