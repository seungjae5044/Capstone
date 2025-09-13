import asyncio
import json
import logging
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import aiohttp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (API_HOST, API_PORT, ENDPOINT_EVALUATION, 
                    ENDPOINT_SUMMARY, LLM_MODEL)
from meeting_evaluator import MeetingEvaluator

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMEvaluator:
    def __init__(self):
        """LLM 평가기 초기화"""
        self.evaluator = MeetingEvaluator(LLM_MODEL)
        self.session = None
        self.meeting_active = False  # 오류 해결: 회의 상태 플래그 추가
        
        # 회의 데이터 저장
        self.meeting_topic = ""
        self.participants = []
        self.statements = []  # 모든 발언 저장
        self.speaker_statements = defaultdict(list)  # 화자별 발언
        self.speaker_scores = defaultdict(lambda: {
            'topic_relevance': [],
            'novelty': [],
            'contribution_ratio': 0.0
        })
        
        # 통계 데이터
        self.total_statements = 0
        self.start_time = None
        
        logger.info("LLM 평가기 초기화 완료")

    async def create_session(self):
        """HTTP 세션 생성"""
        self.session = aiohttp.ClientSession()
        logger.info("HTTP 세션 생성 완료")

    def evaluate_statement(self, meeting_topic: str, previous_statements: List[str], current_statement: str, user_id: str) -> Dict:
        """문장 평가"""
        return self.evaluator.evaluate_statement(meeting_topic, previous_statements, current_statement, user_id)

    def update_speaker_statistics(self, speaker_id: int, topic_relevance: int, novelty: int):
        """화자별 통계 업데이트"""
        self.speaker_scores[speaker_id]['topic_relevance'].append(topic_relevance)
        self.speaker_scores[speaker_id]['novelty'].append(novelty)
        
        # 기여도 계산 (발언 비율)
        self.total_statements += 1
        for spk_id in self.speaker_scores:
            self.speaker_scores[spk_id]['contribution_ratio'] = len(self.speaker_scores[spk_id]['topic_relevance']) / self.total_statements

    def get_speaker_averages(self) -> Dict:
        """화자별 평균 점수 계산"""
        averages = {}
        for speaker_id, scores in self.speaker_scores.items():
            if scores['topic_relevance']:
                avg_topic = sum(scores['topic_relevance']) / len(scores['topic_relevance'])
                avg_novelty = sum(scores['novelty']) / len(scores['novelty'])
                contribution = scores['contribution_ratio']
                
                averages[speaker_id] = {
                    'avg_topic_relevance': round(avg_topic, 2),
                    'avg_novelty': round(avg_novelty, 2),
                    'contribution_ratio': round(contribution * 100, 2),
                    'total_statements': len(scores['topic_relevance'])
                }
        
        return averages

    async def fetch_transcriptions(self):
        """API 서버에서 변환된 텍스트 가져오기"""
        if not self.session:
            return []
            
        try:
            url = f"http://{API_HOST}:{API_PORT}/api/data"
            async with self.session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get('transcriptions', [])
                else:
                    logger.error(f"데이터 가져오기 실패: {response.status}")
                    return []
        except Exception as e:
            logger.error(f"데이터 가져오기 오류: {e}")
            return []

    async def send_evaluation(self, statement_data):
        """평가 결과 전송"""
        if not self.session:
            return
            
        try:
            url = f"http://{API_HOST}:{API_PORT}{ENDPOINT_EVALUATION}"
            async with self.session.post(url, json=statement_data) as response:
                if response.status == 200:
                    logger.info(f"평가 결과 전송 성공: 화자 {statement_data['speaker_id']}")
                else:
                    logger.error(f"평가 결과 전송 실패: {response.status}")
        except Exception as e:
            logger.error(f"평가 결과 전송 오류: {e}")

    async def send_speaker_averages(self, averages):
        """화자별 평균 점수 전송"""
        if not self.session:
            return
            
        try:
            message = {
                'type': 'speaker_averages',
                'data': averages,
                'timestamp': time.time()
            }
            url = f"http://{API_HOST}:{API_PORT}{ENDPOINT_EVALUATION}"
            async with self.session.post(url, json=message) as response:
                if response.status == 200:
                    logger.info("평균 점수 전송 성공")
                else:
                    logger.error(f"평균 점수 전송 실패: {response.status}")
        except Exception as e:
            logger.error(f"평균 점수 전송 오류: {e}")

    async def send_control_message(self, command, **kwargs):
        """제어 메시지 전송"""
        if not self.session:
            return
            
        try:
            message = {
                'command': command,
                'timestamp': time.time(),
                **kwargs
            }
            url = f"http://{API_HOST}:{API_PORT}{ENDPOINT_CONTROL}"
            async with self.session.post(url, json=message) as response:
                if response.status == 200:
                    logger.info(f"제어 메시지 전송 성공: {command}")
                else:
                    logger.error(f"제어 메시지 전송 실패: {response.status}")
        except Exception as e:
            logger.error(f"제어 메시지 전송 오류: {e}")

    async def send_summary(self, summary_data):
        """회의 요약 전송"""
        if not self.session:
            return
            
        try:
            url = f"http://{API_HOST}:{API_PORT}{ENDPOINT_SUMMARY}"
            async with self.session.post(url, json=summary_data) as response:
                if response.status == 200:
                    logger.info("회의 요약 전송 성공")
                else:
                    logger.error(f"회의 요약 전송 실패: {response.status}")
        except Exception as e:
            logger.error(f"회의 요약 전송 오류: {e}")

    async def process_transcriptions(self):
        """변환된 텍스트 처리"""
        try:
            transcriptions = await self.fetch_transcriptions()
            
            for transcription in transcriptions:
                speaker_id = transcription['speaker_id']
                text = transcription['text']
                timestamp = transcription['timestamp']
                
                if speaker_id == -1 or not text.strip():
                    continue
                
                # 이미 처리된 발언인지 확인
                if any(stmt['text'] == text and stmt['speaker_id'] == speaker_id for stmt in self.statements):
                    continue
                
                logger.info(f"처리 중: 화자 {speaker_id} - {text}")
                
                # 발언 저장
                statement_data = {
                    'speaker_id': speaker_id,
                    'text': text,
                    'timestamp': timestamp
                }
                self.statements.append(statement_data)
                self.speaker_statements[speaker_id].append(text)
                
                # 이전 발언들 수집
                previous_statements = []
                for stmt in self.statements[:-1]:  # 현재 발언 제외
                    previous_statements.append(stmt['text'])
                
                # LLM 평가
                evaluation = self.evaluate_statement(
                    self.meeting_topic,
                    previous_statements,
                    text,
                    f"USER{speaker_id:03d}"
                )
                
                # 통계 업데이트
                self.update_speaker_statistics(
                    speaker_id,
                    evaluation['topic_relevance'],
                    evaluation['novelty']
                )
                
                # 평가 결과 저장
                statement_data.update({
                    'topic_relevance': evaluation['topic_relevance'],
                    'novelty': evaluation['novelty'],
                    'explanation': evaluation['explanation']
                })
                
                # 평가 결과 전송
                await self.send_evaluation(statement_data)
                
                # 화자별 평균 점수 전송
                averages = self.get_speaker_averages()
                await self.send_speaker_averages(averages)
                
        except Exception as e:
            logger.error(f"변환 텍스트 처리 오류: {e}")

    async def generate_meeting_summary(self):
        """회의 요약 생성"""
        if not self.statements:
            return
            
        try:
            # 모든 발언을 하나의 텍스트로 결합
            all_text = "\n".join([f"화자{stmt['speaker_id']}: {stmt['text']}" for stmt in self.statements])
            
            # 요약 프롬프트 생성
            summary_prompt = f"""회의 주제: {self.meeting_topic}

회의 내용:
{all_text}

위 회의 내용을 간결하게 요약해주세요. 주요 논의 사항, 결정 사항, 다음 단계 등을 포함해주세요.

요약:"""
            
            # LLM으로 요약 생성
            inputs = self.evaluator.tokenizer(summary_prompt, return_tensors="pt").to(self.evaluator.device)
            
            with torch.no_grad():
                outputs = self.evaluator.model.generate(
                    **inputs,
                    max_new_tokens=500,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.evaluator.tokenizer.eos_token_id
                )
            
            summary = self.evaluator.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            # 최종 요약 데이터
            final_summary = {
                'type': 'meeting_summary',
                'topic': self.meeting_topic,
                'summary': summary,
                'statistics': {
                    'total_statements': len(self.statements),
                    'total_speakers': len(self.speaker_statements),
                    'duration_minutes': (time.time() - self.start_time) / 60 if self.start_time else 0
                },
                'speaker_averages': self.get_speaker_averages(),
                'all_statements': self.statements
            }
            
            # 요약 전송
            await self.send_summary(final_summary)
            
            logger.info("회의 요약 생성 완료")
            
        except Exception as e:
            logger.error(f"회의 요약 생성 오류: {e}")

    async def check_control_messages(self):
        """제어 메시지 확인"""
        if not self.session:
            return
            
        try:
            url = f"http://{API_HOST}:{API_PORT}/api/data"
            async with self.session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    # 회의 시작/종료 상태 확인
                    if data.get('meeting_active') and not self.meeting_active:
                        # 회의가 시작됨
                        self.meeting_topic = data.get('meeting_topic', '')
                        self.participants = data.get('participants', [])
                        self.start_time = time.time()
                        logger.info(f"회의 시작 감지: {self.meeting_topic}")
                        
                    elif not data.get('meeting_active') and self.meeting_active:
                        # 회의가 종료됨
                        self.meeting_active = False
                        await self.generate_meeting_summary()
                        logger.info("회의 종료 감지 및 요약 생성")
                        
                    self.meeting_active = data.get('meeting_active', False)
                    
        except Exception as e:
            logger.error(f"제어 메시지 확인 오류: {e}")

    async def run(self):
        """메인 실행 함수"""
        try:
            await self.create_session()
            logger.info("LLM 평가기를 시작합니다...")
            
            while True:
                # 제어 메시지 확인
                await self.check_control_messages()
                
                # 변환된 텍스트 처리
                await self.process_transcriptions()
                
                # 1초 대기
                await asyncio.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("프로세스 종료 요청됨")
        except Exception as e:
            logger.error(f"실행 중 오류 발생: {e}")
        finally:
            if self.session:
                await self.session.close()

async def main():
    """메인 함수"""
    evaluator = LLMEvaluator()
    await evaluator.run()

if __name__ == "__main__":
    asyncio.run(main()) 