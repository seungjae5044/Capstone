"""
LLM 서비스 레이어
"""
import time
import logging
from typing import Dict, Any, List
from datetime import datetime

from ..llm.evaluator import GemmaEvaluator, EvaluationResult
from ..llm.summarizer import GemmaSummarizer, MeetingSummary

class LLMService:
    """LLM 통합 서비스 클래스"""

    def __init__(self):
        """서비스 초기화"""
        self.logger = logging.getLogger(__name__)

        # 컴포넌트 초기화
        self.evaluator = None
        self.summarizer = None
        self.is_initialized = False

        # 성능 측정
        self.evaluation_times: List[float] = []
        self.summary_times: List[float] = []

        # 초기화
        self._initialize()

    def _initialize(self) -> None:
        """컴포넌트 초기화"""
        try:
            self.logger.info("LLM 서비스 초기화 중...")

            # Gemma 기반 컴포넌트 초기화
            self.evaluator = GemmaEvaluator()
            self.summarizer = GemmaSummarizer()

            self.is_initialized = True
            self.logger.info("LLM 서비스 초기화 완료")

        except Exception as e:
            self.logger.error(f"LLM 서비스 초기화 실패: {e}")
            raise

    def evaluate_text(self, text: str, speaker_id: int, topic: str) -> EvaluationResult:
        """
        텍스트 평가

        Args:
            text: 평가할 텍스트
            speaker_id: 화자 ID
            topic: 회의 주제

        Returns:
            평가 결과
        """
        if not self.is_initialized:
            raise RuntimeError("LLM 서비스가 초기화되지 않았습니다")

        start_time = time.time()

        try:
            evaluation = self.evaluator.evaluate(text=text, speaker_id=speaker_id, topic=topic)

            # 성능 측정
            processing_time = time.time() - start_time
            self.evaluation_times.append(processing_time)

            return evaluation

        except Exception as e:
            self.logger.error(f"텍스트 평가 중 오류: {e}")
            # 오류 시 기본값 반환
            return EvaluationResult(
                text=text,
                speaker_id=speaker_id,
                topic_relevance=5.0,
                novelty=5.0,
                timestamp=datetime.now(),
                contribution_ratio=0.0
            )

    def summarize_meeting(
        self,
        topic: str,
        num_participants: int,
        duration: float,
        evaluation_results: List[EvaluationResult],
        speaker_stats: Dict[int, Dict[str, float]]
    ) -> MeetingSummary:
        """
        회의 요약 생성

        Args:
            topic: 회의 주제
            num_participants: 참가자 수
            duration: 회의 시간 (초)
            evaluation_results: 평가 결과 리스트
            speaker_stats: 화자별 통계

        Returns:
            회의 요약
        """
        if not self.is_initialized:
            raise RuntimeError("LLM 서비스가 초기화되지 않았습니다")

        start_time = time.time()

        try:
            summary = self.summarizer.summarize_meeting(
                topic=topic,
                num_participants=num_participants,
                duration=duration,
                evaluation_results=evaluation_results,
                speaker_stats=speaker_stats
            )

            # 성능 측정
            processing_time = time.time() - start_time
            self.summary_times.append(processing_time)

            return summary

        except Exception as e:
            self.logger.error(f"회의 요약 생성 중 오류: {e}")
            raise

    def get_speaker_stats(self) -> Dict[int, Dict[str, float]]:
        """
        화자별 통계 조회

        Returns:
            화자별 통계
        """
        if not self.is_initialized:
            return {}

        try:
            return self.evaluator.get_speaker_stats()
        except Exception as e:
            self.logger.error(f"화자 통계 조회 중 오류: {e}")
            return {}

    def get_performance_stats(self) -> Dict[str, Any]:
        """
        성능 통계 조회

        Returns:
            성능 통계
        """
        if not self.is_initialized:
            return {
                "evaluator_stats": {},
                "summarizer_stats": {},
                "service_stats": {
                    "total_evaluations": 0,
                    "total_summaries": 0,
                    "avg_evaluation_time": 0.0,
                    "avg_summary_time": 0.0,
                }
            }

        try:
            evaluator_stats = self.evaluator.get_performance_stats()

            # Summarizer 성능 통계 (간단한 구현)
            summarizer_stats = {
                "total_summaries": len(self.summary_times),
                "avg_processing_time": sum(self.summary_times) / len(self.summary_times) if self.summary_times else 0.0,
            }

            service_stats = {
                "total_evaluations": len(self.evaluation_times),
                "total_summaries": len(self.summary_times),
                "avg_evaluation_time": sum(self.evaluation_times) / len(self.evaluation_times) if self.evaluation_times else 0.0,
                "avg_summary_time": sum(self.summary_times) / len(self.summary_times) if self.summary_times else 0.0,
            }

            return {
                "evaluator_stats": evaluator_stats,
                "summarizer_stats": summarizer_stats,
                "service_stats": service_stats,
            }

        except Exception as e:
            self.logger.error(f"성능 통계 조회 중 오류: {e}")
            return {
                "evaluator_stats": {},
                "summarizer_stats": {},
                "service_stats": {
                    "total_evaluations": 0,
                    "total_summaries": 0,
                    "avg_evaluation_time": 0.0,
                    "avg_summary_time": 0.0,
                }
            }

    def reset(self) -> None:
        """상태 초기화"""
        if self.evaluator:
            self.evaluator = GemmaEvaluator()  # 재초기화
        if self.summarizer:
            self.summarizer = GemmaSummarizer()  # 재초기화

        self.evaluation_times.clear()
        self.summary_times.clear()

        self.logger.info("LLM 서비스 상태 초기화 완료")