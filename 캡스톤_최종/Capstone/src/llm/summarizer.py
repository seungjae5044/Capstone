"""
LLM 기반 회의 요약 모듈
"""
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime
import json
import openai
from rich.console import Console
import numpy as np

from .evaluator import EvaluationResult
from ..config.settings import LLM_SETTINGS, ENV_SETTINGS

@dataclass
class MeetingSummary:
    """회의 요약 데이터 클래스"""
    topic: str
    participants: int
    duration: float
    summary: str
    key_points: List[str]
    action_items: List[str]
    speaker_summaries: Dict[int, Dict[str, Any]]
    timestamp: datetime
    metadata: Dict[str, Any]

class MeetingSummarizer:
    """회의 요약 클래스"""
    
    def __init__(
        self,
        model: str = LLM_SETTINGS["model"],
        temperature: float = LLM_SETTINGS["temperature"],
        max_tokens: int = LLM_SETTINGS["max_tokens"],
    ):
        """
        회의 요약기 초기화
        
        Args:
            model: LLM 모델 이름
            temperature: 샘플링 온도
            max_tokens: 최대 토큰 수
        """
        self.console = Console()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # OpenAI API 키 설정
        if api_key := ENV_SETTINGS.get("openai_api_key"):
            openai.api_key = api_key
        else:
            raise ValueError("OpenAI API 키가 설정되지 않았습니다.")
        
        # 성능 측정용
        self.processing_times: List[float] = []
        self.total_summaries: int = 0
    
    def summarize_meeting(
        self,
        topic: str,
        num_participants: int,
        duration: float,
        evaluation_results: List[EvaluationResult],
        speaker_stats: Dict[int, Dict[str, float]],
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
        start_time = time.time()
        
        try:
            # 프롬프트 생성
            prompt = self._create_summary_prompt(
                topic,
                num_participants,
                duration,
                evaluation_results,
                speaker_stats,
            )
            
            # LLM 호출
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            # 응답 파싱
            result = self._parse_summary_response(
                response,
                topic,
                num_participants,
                duration,
                speaker_stats,
            )
            
            # 성능 측정
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.total_summaries += 1
            
            return result
            
        except Exception as e:
            self.console.print(f"[red]❌ 요약 오류: {e}[/red]")
            raise
    
    def _create_summary_prompt(
        self,
        topic: str,
        num_participants: int,
        duration: float,
        evaluation_results: List[EvaluationResult],
        speaker_stats: Dict[int, Dict[str, float]],
    ) -> str:
        """
        요약 프롬프트 생성
        
        Args:
            topic: 회의 주제
            num_participants: 참가자 수
            duration: 회의 시간 (초)
            evaluation_results: 평가 결과 리스트
            speaker_stats: 화자별 통계
            
        Returns:
            프롬프트 문자열
        """
        # 회의 정보
        prompt = f"""
회의 정보:
- 주제: {topic}
- 참가자 수: {num_participants}명
- 회의 시간: {duration/60:.1f}분

화자별 통계:
"""
        
        # 화자별 통계 추가
        for speaker_id, stats in speaker_stats.items():
            prompt += f"\n화자 {speaker_id}:"
            prompt += f"\n- 평균 주제 일치성: {stats['avg_topic_relevance']:.1f}/10"
            prompt += f"\n- 평균 신규성: {stats['avg_novelty']:.1f}/10"
            prompt += f"\n- 기여도: {stats['contribution_ratio']*100:.1f}%"
        
        # 발언 내용 추가
        prompt += "\n\n발언 내용:"
        for result in evaluation_results:
            prompt += f"\n화자 {result.speaker_id}: {result.text}"
            prompt += f" (주제 일치성: {result.topic_relevance:.1f}, 신규성: {result.novelty:.1f})"
        
        prompt += "\n\n위 내용을 바탕으로 다음 형식으로 요약해주세요:"
        prompt += """
{
    "summary": "전체 회의 요약",
    "key_points": ["주요 논의 사항 1", "주요 논의 사항 2", ...],
    "action_items": ["실행 항목 1", "실행 항목 2", ...],
    "speaker_summaries": {
        "1": {
            "summary": "화자 1의 기여 요약",
            "strengths": ["강점 1", "강점 2", ...],
            "suggestions": ["개선 제안 1", "개선 제안 2", ...]
        },
        ...
    }
}"""
        
        return prompt
    
    def _get_system_prompt(self) -> str:
        """
        시스템 프롬프트 반환
        
        Returns:
            시스템 프롬프트 문자열
        """
        return """
당신은 회의 요약 전문가입니다. 회의 내용을 다음 항목으로 요약해주세요:

1. 전체 회의 요약
- 회의의 주요 목적과 달성한 내용
- 전체적인 논의 흐름
- 중요한 결정 사항

2. 주요 논의 사항
- 핵심적인 논의 주제들
- 중요한 의견과 제안
- 합의된 사항

3. 실행 항목
- 구체적인 액션 아이템
- 담당자와 기한이 명시된 작업
- 후속 조치 사항

4. 화자별 요약
- 각 참가자의 주요 기여
- 강점과 개선점
- 구체적인 피드백

요약은 객관적이고 명확하게 작성해주세요.
"""
    
    def _parse_summary_response(
        self,
        response: Dict[str, Any],
        topic: str,
        num_participants: int,
        duration: float,
        speaker_stats: Dict[int, Dict[str, float]],
    ) -> MeetingSummary:
        """
        LLM 응답 파싱
        
        Args:
            response: LLM 응답
            topic: 회의 주제
            num_participants: 참가자 수
            duration: 회의 시간 (초)
            speaker_stats: 화자별 통계
            
        Returns:
            회의 요약
        """
        try:
            # 응답 텍스트에서 JSON 추출
            content = response.choices[0].message.content
            result = json.loads(content)
            
            return MeetingSummary(
                topic=topic,
                participants=num_participants,
                duration=duration,
                summary=result["summary"],
                key_points=result["key_points"],
                action_items=result["action_items"],
                speaker_summaries={
                    int(speaker_id): summary
                    for speaker_id, summary in result["speaker_summaries"].items()
                },
                timestamp=datetime.now(),
                metadata={
                    "model": self.model,
                    "temperature": self.temperature,
                    "speaker_stats": speaker_stats,
                }
            )
            
        except Exception as e:
            self.console.print(f"[red]❌ 응답 파싱 오류: {e}[/red]")
            raise
    
    def get_performance_stats(self) -> Dict[str, float]:
        """
        성능 통계 계산
        
        Returns:
            성능 통계 딕셔너리
        """
        if not self.processing_times:
            return {
                "avg_processing_time": 0.0,
                "min_processing_time": 0.0,
                "max_processing_time": 0.0,
                "total_summaries": 0,
            }
        
        return {
            "avg_processing_time": np.mean(self.processing_times[-10:]),
            "min_processing_time": np.min(self.processing_times),
            "max_processing_time": np.max(self.processing_times),
            "total_summaries": self.total_summaries,
        }
    
    def reset(self) -> None:
        """상태 초기화"""
        self.processing_times.clear()
        self.total_summaries = 0 