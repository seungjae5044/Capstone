#!/usr/bin/env python3
"""
LLM 환경에서 실행되는 문장 평가 프로세스
conda activate llm 환경에서 실행
"""

import time
import sys
from pathlib import Path
from typing import List, Dict, Optional
import re
import torch
from dataclasses import dataclass
import json

# 프로젝트 루트 경로 추가
project_root = Path(__file__).parent
sys.path.append(str(project_root))

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
except ImportError as e:
    print(f"필요한 라이브러리를 import할 수 없습니다: {e}")
    print("conda activate llm 환경에서 실행하세요.")
    sys.exit(1)

from communication import CommunicationManager, TranscriptionMessage, EvaluationMessage, SpeakerStats

class LLMEvaluator:
    """LLM을 사용한 회의 문장 평가"""
    
    def __init__(self, comm_manager: CommunicationManager):
        self.comm_manager = comm_manager
        self.model = None
        self.tokenizer = None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        
        # 평가 데이터 저장
        self.all_sentences = []  # 전체 문장 기록
        self.speaker_evaluations = {}  # 화자별 평가 누적
        self.meeting_topic = ""
        self.num_participants = 0
        
        print(f"디바이스: {self.device}")
        
    def initialize_model(self):
        """LLM 모델 초기화"""
        model_name = "Bllossom/llama-3.2-Korean-Bllossom-3B"
        print(f"LLM 모델 로딩 중: {model_name}")
        
        try:
            # 토크나이저 로드
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # 모델 로드 (메모리 최적화)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "mps" else torch.float32,
                device_map="auto" if self.device != "cpu" else None,
                low_cpu_mem_usage=True
            )
            
            if self.device == "mps":
                self.model = self.model.to(self.device)
            
            print("✓ LLM 모델 로드 완료")
            return True
            
        except Exception as e:
            print(f"✗ LLM 모델 로드 실패: {e}")
            return False
    
    def start_evaluation(self):
        """평가 프로세스 시작"""
        print("🧠 LLM 평가 프로세스 시작")
        
        # 설정 정보 받기
        config = self.comm_manager.get_config()
        self.meeting_topic = config.get('meeting_topic', '일반 회의')
        self.num_participants = config.get('num_participants', 2)
        
        print(f"회의 주제: {self.meeting_topic}")
        print(f"참여자 수: {self.num_participants}명")
        
        try:
            while self.comm_manager.is_running.value:
                # 음성 인식 결과 수신
                transcription = self.comm_manager.receive_transcription(timeout=1.0)
                if transcription:
                    self._evaluate_sentence(transcription)
                
                # 제어 명령 확인
                control = self.comm_manager.receive_control()
                if control and control['command'] == 'stop':
                    break
                    
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n⏹️  평가 프로세스 중지")
        except Exception as e:
            print(f"평가 프로세스 오류: {e}")
    
    def _evaluate_sentence(self, transcription: TranscriptionMessage):
        """문장 평가"""
        try:
            # 평가 수행
            topic_relevance, novelty = self._perform_llm_evaluation(
                transcription.text, 
                transcription.speaker_id
            )
            
            # 평가 결과 저장
            evaluation = EvaluationMessage(
                text=transcription.text,
                speaker_id=transcription.speaker_id,
                timestamp=transcription.timestamp,
                topic_relevance=topic_relevance,
                novelty=novelty
            )
            
            # 전체 문장 기록에 추가
            self.all_sentences.append({
                'text': transcription.text,
                'speaker_id': transcription.speaker_id,
                'timestamp': transcription.timestamp,
                'topic_relevance': topic_relevance,
                'novelty': novelty
            })
            
            # 화자별 통계 업데이트
            self._update_speaker_stats(transcription.speaker_id, topic_relevance, novelty)
            
            # 결과 전송
            self.comm_manager.send_evaluation(evaluation)
            
            # 터미널에 평가 결과 출력
            print(f"📊 [{transcription.speaker_id}] 주제일치: {topic_relevance}/10, 신규성: {novelty}/10")
            
        except Exception as e:
            print(f"문장 평가 오류: {e}")
    
    def _perform_llm_evaluation(self, text: str, speaker_id: str) -> tuple[int, int]:
        """LLM을 사용한 실제 평가"""
        try:
            # 주제 일치성 평가
            topic_score = self._evaluate_topic_relevance(text)
            
            # 신규성 평가
            novelty_score = self._evaluate_novelty(text, speaker_id)
            
            return topic_score, novelty_score
            
        except Exception as e:
            print(f"LLM 평가 오류: {e}")
            # 오류 발생 시 기본값 반환
            return 5, 5
    
    def _evaluate_topic_relevance(self, text: str) -> int:
        """주제 일치성 평가 (1-10)"""
        prompt = f"""다음 문장이 회의 주제 '{self.meeting_topic}'와 얼마나 관련있는지 1-10점으로 평가해주세요.
1점: 전혀 관련없음
5점: 보통
10점: 매우 관련있음

문장: "{text}"

점수만 숫자로 답해주세요 (1-10):"""
        
        try:
            score = self._query_llm(prompt)
            # 숫자 추출
            score_match = re.search(r'\b([1-9]|10)\b', score)
            if score_match:
                return int(score_match.group(1))
            else:
                return 5  # 기본값
        except:
            return 5
    
    def _evaluate_novelty(self, text: str, speaker_id: str) -> int:
        """신규성 평가 (1-10)"""
        # 최근 문장들과 비교
        recent_sentences = [s['text'] for s in self.all_sentences[-10:] if s['text'] != text]
        
        if not recent_sentences:
            return 10  # 첫 문장은 최고 신규성
        
        prompt = f"""다음 문장이 최근 회의 내용과 비교했을 때 얼마나 새로운 내용인지 1-10점으로 평가해주세요.
1점: 이미 언급된 내용의 반복
5점: 보통
10점: 완전히 새로운 내용

최근 언급된 내용들:
{chr(10).join(f'- {s}' for s in recent_sentences[-5:])}

평가할 문장: "{text}"

점수만 숫자로 답해주세요 (1-10):"""
        
        try:
            score = self._query_llm(prompt)
            # 숫자 추출
            score_match = re.search(r'\b([1-9]|10)\b', score)
            if score_match:
                return int(score_match.group(1))
            else:
                return 5  # 기본값
        except:
            return 5
    
    def _query_llm(self, prompt: str, max_length: int = 50) -> str:
        """LLM에 질의"""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            
            if self.device == "mps":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 프롬프트 부분 제거
            response = response[len(prompt):].strip()
            
            return response
            
        except Exception as e:
            print(f"LLM 질의 오류: {e}")
            return "5"
    
    def _update_speaker_stats(self, speaker_id: str, topic_score: int, novelty_score: int):
        """화자별 통계 업데이트"""
        if speaker_id not in self.speaker_evaluations:
            self.speaker_evaluations[speaker_id] = {
                'scores': [],
                'total_sentences': 0
            }
        
        self.speaker_evaluations[speaker_id]['scores'].append({
            'topic_relevance': topic_score,
            'novelty': novelty_score
        })
        self.speaker_evaluations[speaker_id]['total_sentences'] += 1
        
        # 평균 계산
        scores = self.speaker_evaluations[speaker_id]['scores']
        avg_topic = sum(s['topic_relevance'] for s in scores) / len(scores)
        avg_novelty = sum(s['novelty'] for s in scores) / len(scores)
        
        # 기여도 계산 (전체 문장 대비 해당 화자 문장 비율)
        total_sentences = len(self.all_sentences)
        speaker_sentences = self.speaker_evaluations[speaker_id]['total_sentences']
        contribution_ratio = speaker_sentences / total_sentences if total_sentences > 0 else 0
        
        # 통계 객체 생성
        stats = SpeakerStats(
            speaker_id=speaker_id,
            total_sentences=speaker_sentences,
            avg_topic_relevance=round(avg_topic, 2),
            avg_novelty=round(avg_novelty, 2),
            contribution_ratio=round(contribution_ratio * 100, 2)  # 백분율
        )
        
        # 공유 메모리에 업데이트
        current_stats = self.comm_manager.get_speaker_stats()
        current_stats[speaker_id] = stats
        self.comm_manager.update_speaker_stats(current_stats)
    
    def generate_summary(self) -> str:
        """회의 요약 생성"""
        if not self.all_sentences:
            return "분석할 회의 내용이 없습니다."
        
        # 전체 문장들을 시간순으로 정렬
        sorted_sentences = sorted(self.all_sentences, key=lambda x: x['timestamp'])
        
        # 요약용 텍스트 구성
        meeting_text = "\n".join([
            f"[{s['speaker_id']}] {s['text']}" for s in sorted_sentences
        ])
        
        prompt = f"""다음은 '{self.meeting_topic}' 주제의 회의 내용입니다. 
회의 내용을 요약하고 주요 논점, 결론, 개선사항 등을 포함해서 정리해주세요.

회의 내용:
{meeting_text}

회의 요약:"""
        
        try:
            summary = self._query_llm(prompt, max_length=300)
            return summary
        except Exception as e:
            print(f"요약 생성 오류: {e}")
            return "요약 생성 중 오류가 발생했습니다."

def main():
    """메인 함수"""
    print("LLM 평가 프로세스 시작")
    
    # 간단한 테스트
    try:
        import torch
        print(f"PyTorch 버전: {torch.__version__}")
        print(f"MPS 사용 가능: {torch.backends.mps.is_available()}")
    except Exception as e:
        print(f"PyTorch 테스트 실패: {e}")

if __name__ == "__main__":
    main() 