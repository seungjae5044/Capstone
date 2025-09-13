"""
Google Gemma-3-270M 기반 회의 평가 모듈
Apple Silicon MacBook Air M1 최적화
"""
import logging
import torch
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
import json
import re
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

from src.llm.model_loader import get_global_model_loader
from src.config.settings import GEMMA_SETTINGS, EVALUATION_SETTINGS

logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """평가 결과 데이터 클래스"""
    text: str
    speaker_id: str
    topic_relevance: float  # 0-10
    novelty: float         # 0-10
    contribution_ratio: float  # 0-100 (%)
    timestamp: datetime
    processing_time: float
    confidence: float = 0.8

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        result = asdict(self)
        result['timestamp'] = self.timestamp.isoformat()
        return result

@dataclass
class SpeakerStats:
    """화자별 통계 데이터 클래스"""
    speaker_id: str
    total_statements: int
    avg_topic_relevance: float
    avg_novelty: float
    total_contribution_ratio: float
    first_appearance: datetime
    last_appearance: datetime

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        result = asdict(self)
        result['first_appearance'] = self.first_appearance.isoformat()
        result['last_appearance'] = self.last_appearance.isoformat()
        return result

class GemmaEvaluator:
    """Google Gemma-3-270M 기반 회의 평가 클래스"""

    def __init__(self):
        self.model_loader = get_global_model_loader()
        self.model = None
        self.tokenizer = None
        self.is_initialized = False

        # 평가 기준 설정
        self.topic_weight = EVALUATION_SETTINGS["topic_relevance_weight"]
        self.novelty_weight = EVALUATION_SETTINGS["novelty_weight"]
        self.contribution_weight = EVALUATION_SETTINGS["contribution_weight"]
        self.min_sentence_length = EVALUATION_SETTINGS["min_sentence_length"]
        self.max_sentence_length = EVALUATION_SETTINGS["max_sentence_length"]

        # 회의 컨텍스트
        self.meeting_topic = ""
        self.meeting_context = []
        self.evaluation_history = []

        # 화자별 통계
        self.speaker_stats: Dict[str, SpeakerStats] = {}
        self.total_evaluations = 0

        # 성능 통계
        self.total_processing_time = 0.0
        self.avg_processing_time = 0.0

        # 비동기 처리용 executor
        self.executor = ThreadPoolExecutor(max_workers=2)

        logger.info("GemmaEvaluator 초기화 완료")

    def initialize(self, meeting_topic: str = "일반 회의") -> bool:
        """평가기 초기화"""
        try:
            if not self.is_initialized:
                # 모델 로드
                self.model, self.tokenizer = self.model_loader.load_model()
                self.is_initialized = True

            # 회의 컨텍스트 설정
            self.meeting_topic = meeting_topic
            self.meeting_context.clear()
            self.evaluation_history.clear()
            self.speaker_stats.clear()
            self.total_evaluations = 0

            logger.info(f"✅ 평가기 초기화 완료 (주제: {meeting_topic})")
            return True

        except Exception as e:
            logger.error(f"❌ 평가기 초기화 실패: {e}")
            return False

    def evaluate_statement(self, text: str, speaker_id: str, timestamp: Optional[datetime] = None) -> EvaluationResult:
        """단일 발언 평가"""
        if not self.is_initialized:
            raise RuntimeError("평가기가 초기화되지 않았습니다")

        if timestamp is None:
            timestamp = datetime.now()

        start_time = time.time()

        try:
            # 텍스트 길이 검증
            if len(text) < self.min_sentence_length:
                return self._create_default_result(text, speaker_id, timestamp, "텍스트가 너무 짧음")

            if len(text) > self.max_sentence_length:
                text = text[:self.max_sentence_length]
                logger.warning(f"텍스트가 잘림: {len(text)}자로 제한")

            # 주제일치성 평가
            topic_relevance = self._evaluate_topic_relevance(text)

            # 신규성 평가
            novelty = self._evaluate_novelty(text, speaker_id)

            # 기여도 계산
            contribution_ratio = self._calculate_contribution_ratio(speaker_id)

            processing_time = time.time() - start_time

            # 결과 생성
            result = EvaluationResult(
                text=text,
                speaker_id=speaker_id,
                topic_relevance=topic_relevance,
                novelty=novelty,
                contribution_ratio=contribution_ratio,
                timestamp=timestamp,
                processing_time=processing_time,
                confidence=0.8
            )

            # 통계 업데이트
            self._update_statistics(result)

            # 평가 히스토리에 추가
            self.evaluation_history.append(result)
            self.meeting_context.append({
                "text": text,
                "speaker_id": speaker_id,
                "timestamp": timestamp
            })

            logger.debug(f"평가 완료: {speaker_id} - 주제:{topic_relevance:.1f}, 신규성:{novelty:.1f}")
            return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"평가 실패: {e}")
            return self._create_default_result(text, speaker_id, timestamp, str(e), processing_time)

    async def evaluate_statement_async(self, text: str, speaker_id: str, timestamp: Optional[datetime] = None) -> EvaluationResult:
        """비동기 발언 평가"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.evaluate_statement, text, speaker_id, timestamp)

    def _evaluate_topic_relevance(self, text: str) -> float:
        """주제일치성 평가 (0-10)"""
        try:
            prompt = self._create_topic_prompt(text)
            response = self._query_model(prompt, max_tokens=50)
            score = self._extract_score_from_response(response, "topic_relevance", default=5.0)
            return max(0.0, min(10.0, score))

        except Exception as e:
            logger.error(f"주제일치성 평가 실패: {e}")
            return 5.0

    def _evaluate_novelty(self, text: str, speaker_id: str) -> float:
        """신규성 평가 (0-10)"""
        try:
            # 최근 발언들과 비교
            recent_texts = self._get_recent_texts(exclude_speaker=None, limit=5)

            if not recent_texts:
                return 8.0  # 첫 발언은 높은 신규성

            prompt = self._create_novelty_prompt(text, recent_texts)
            response = self._query_model(prompt, max_tokens=50)
            score = self._extract_score_from_response(response, "novelty", default=5.0)
            return max(0.0, min(10.0, score))

        except Exception as e:
            logger.error(f"신규성 평가 실패: {e}")
            return 5.0

    def _calculate_contribution_ratio(self, speaker_id: str) -> float:
        """기여도 계산 (백분율)"""
        if not self.evaluation_history:
            return 100.0  # 첫 발언

        # 해당 화자의 발언 수
        speaker_count = sum(1 for eval in self.evaluation_history if eval.speaker_id == speaker_id) + 1
        total_count = len(self.evaluation_history) + 1

        return (speaker_count / total_count) * 100

    def _create_topic_prompt(self, text: str) -> str:
        """주제일치성 평가 프롬프트 생성"""
        return f"""{GEMMA_SETTINGS["system_prompt"]}

회의 주제: {self.meeting_topic}
평가할 발언: "{text}"

이 발언이 회의 주제와 얼마나 관련이 있는지 0-10점으로 평가하세요.
0점: 전혀 관련 없음
5점: 보통
10점: 매우 관련 있음

JSON 형식으로 답변하세요:
{{"topic_relevance": 점수}}

평가:"""

    def _create_novelty_prompt(self, text: str, recent_texts: List[str]) -> str:
        """신규성 평가 프롬프트 생성"""
        context = "\n".join(f"- {t}" for t in recent_texts[-3:])  # 최근 3개만

        return f"""{GEMMA_SETTINGS["system_prompt"]}

최근 회의 발언들:
{context}

새로운 발언: "{text}"

이 발언이 최근 발언들과 비교하여 얼마나 새로운 정보나 관점을 제공하는지 0-10점으로 평가하세요.
0점: 완전한 반복
5점: 부분적으로 새로움
10점: 완전히 새로운 정보/관점

JSON 형식으로 답변하세요:
{{"novelty": 점수}}

평가:"""

    def _query_model(self, prompt: str, max_tokens: int = 100) -> str:
        """모델에 질의"""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

            # 디바이스로 이동
            if self.model_loader.device != "cpu":
                inputs = {k: v.to(self.model_loader.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=GEMMA_SETTINGS["temperature"],
                    top_p=GEMMA_SETTINGS["top_p"],
                    top_k=GEMMA_SETTINGS["top_k"],
                    do_sample=GEMMA_SETTINGS["do_sample"],
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=GEMMA_SETTINGS["eos_token_id"]
                )

            # 응답 디코딩 (프롬프트 부분 제거)
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = full_response[len(prompt):].strip()

            return response

        except Exception as e:
            logger.error(f"모델 질의 실패: {e}")
            return ""

    def _extract_score_from_response(self, response: str, score_key: str, default: float = 5.0) -> float:
        """응답에서 점수 추출"""
        try:
            # JSON 형식 시도
            json_match = re.search(r'\{[^}]*\}', response)
            if json_match:
                json_data = json.loads(json_match.group())
                if score_key in json_data:
                    return float(json_data[score_key])

            # 숫자 패턴 검색
            number_pattern = r'(\d+(?:\.\d+)?)'
            numbers = re.findall(number_pattern, response)
            if numbers:
                score = float(numbers[0])
                return max(0.0, min(10.0, score))

            return default

        except Exception as e:
            logger.error(f"점수 추출 실패: {e}")
            return default

    def _get_recent_texts(self, exclude_speaker: Optional[str] = None, limit: int = 5) -> List[str]:
        """최근 발언 텍스트 가져오기"""
        texts = []
        for eval in self.evaluation_history[-limit:]:
            if exclude_speaker is None or eval.speaker_id != exclude_speaker:
                texts.append(eval.text)
        return texts

    def _update_statistics(self, result: EvaluationResult):
        """통계 업데이트"""
        speaker_id = result.speaker_id
        timestamp = result.timestamp

        # 화자별 통계 업데이트
        if speaker_id in self.speaker_stats:
            stats = self.speaker_stats[speaker_id]
            stats.total_statements += 1
            stats.avg_topic_relevance = (
                (stats.avg_topic_relevance * (stats.total_statements - 1) + result.topic_relevance)
                / stats.total_statements
            )
            stats.avg_novelty = (
                (stats.avg_novelty * (stats.total_statements - 1) + result.novelty)
                / stats.total_statements
            )
            stats.total_contribution_ratio = result.contribution_ratio
            stats.last_appearance = timestamp

        else:
            # 새 화자
            self.speaker_stats[speaker_id] = SpeakerStats(
                speaker_id=speaker_id,
                total_statements=1,
                avg_topic_relevance=result.topic_relevance,
                avg_novelty=result.novelty,
                total_contribution_ratio=result.contribution_ratio,
                first_appearance=timestamp,
                last_appearance=timestamp
            )

        # 전체 통계 업데이트
        self.total_evaluations += 1
        self.total_processing_time += result.processing_time
        self.avg_processing_time = self.total_processing_time / self.total_evaluations

    def _create_default_result(self, text: str, speaker_id: str, timestamp: datetime,
                             error: str = "", processing_time: float = 0.0) -> EvaluationResult:
        """기본 결과 생성"""
        return EvaluationResult(
            text=text,
            speaker_id=speaker_id,
            topic_relevance=5.0,
            novelty=5.0,
            contribution_ratio=0.0,
            timestamp=timestamp,
            processing_time=processing_time,
            confidence=0.1
        )

    def get_speaker_statistics(self) -> Dict[str, SpeakerStats]:
        """화자별 통계 반환"""
        return self.speaker_stats.copy()

    def get_overall_statistics(self) -> Dict[str, Any]:
        """전체 통계 반환"""
        if not self.evaluation_history:
            return {
                "total_evaluations": 0,
                "avg_topic_relevance": 0.0,
                "avg_novelty": 0.0,
                "total_speakers": 0,
                "avg_processing_time": 0.0
            }

        avg_topic = sum(e.topic_relevance for e in self.evaluation_history) / len(self.evaluation_history)
        avg_novelty = sum(e.novelty for e in self.evaluation_history) / len(self.evaluation_history)

        return {
            "total_evaluations": self.total_evaluations,
            "avg_topic_relevance": avg_topic,
            "avg_novelty": avg_novelty,
            "total_speakers": len(self.speaker_stats),
            "avg_processing_time": self.avg_processing_time,
            "meeting_topic": self.meeting_topic
        }

    def export_results(self) -> Dict[str, Any]:
        """평가 결과 전체 내보내기"""
        return {
            "meeting_topic": self.meeting_topic,
            "timestamp": datetime.now().isoformat(),
            "overall_stats": self.get_overall_statistics(),
            "speaker_stats": {k: v.to_dict() for k, v in self.speaker_stats.items()},
            "evaluation_history": [e.to_dict() for e in self.evaluation_history]
        }

    def cleanup(self):
        """리소스 정리"""
        if self.executor:
            self.executor.shutdown(wait=False)

        self.evaluation_history.clear()
        self.meeting_context.clear()
        self.speaker_stats.clear()

        logger.info("GemmaEvaluator 정리 완료")

    def __del__(self):
        """소멸자"""
        self.cleanup()

# 전역 인스턴스 관리
_global_evaluator: Optional[GemmaEvaluator] = None

def get_global_evaluator() -> GemmaEvaluator:
    """전역 평가기 인스턴스 반환"""
    global _global_evaluator
    if _global_evaluator is None:
        _global_evaluator = GemmaEvaluator()
    return _global_evaluator

if __name__ == "__main__":
    # 테스트 코드
    async def test_evaluator():
        evaluator = GemmaEvaluator()

        try:
            if evaluator.initialize("AI 기술 발전 방향"):
                print("✅ 평가기 초기화 성공")

                # 테스트 발언들
                test_statements = [
                    ("speaker_1", "AI 기술의 발전으로 우리 업무 효율성이 크게 향상될 것 같습니다."),
                    ("speaker_2", "특히 자연어 처리 분야에서의 발전이 눈에 띄네요."),
                    ("speaker_1", "맞습니다. GPT와 같은 모델들이 정말 인상적이었어요."),
                    ("speaker_2", "하지만 윤리적 문제도 함께 고려해야 할 것 같습니다.")
                ]

                # 평가 수행
                for speaker_id, text in test_statements:
                    result = await evaluator.evaluate_statement_async(text, speaker_id)
                    print(f"{speaker_id}: 주제일치={result.topic_relevance:.1f}, 신규성={result.novelty:.1f}")

                # 통계 출력
                print("\n화자별 통계:")
                for speaker_id, stats in evaluator.get_speaker_statistics().items():
                    print(f"{speaker_id}: 발언={stats.total_statements}, "
                          f"평균주제일치={stats.avg_topic_relevance:.1f}, "
                          f"평균신규성={stats.avg_novelty:.1f}")

                print(f"\n전체 통계: {evaluator.get_overall_statistics()}")

            else:
                print("❌ 평가기 초기화 실패")

        except Exception as e:
            print(f"테스트 실패: {e}")
        finally:
            evaluator.cleanup()

    # 비동기 테스트 실행
    import asyncio
    asyncio.run(test_evaluator())