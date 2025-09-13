import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import redis
import json
import time
from collections import defaultdict

class LLMEvaluator:
    def __init__(self, redis_host='localhost', redis_port=6379, meeting_topic: str | None = None):
        self.redis_client = redis.Redis(host=redis_host, port=redis_port)
        self.meeting_topic = meeting_topic or ""
        
        # LLM 모델 초기화
        self.model_name = "Bllossom/llama-3.2-Korean-Bllossom-3B"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.float16
        )
        
        # 평가 결과 저장
        self.scores = defaultdict(lambda: {
            "topic_relevance": [],
            "novelty": [],
            "contribution": 0
        })
        
    def evaluate_sentence(self, text, speaker, meeting_topic):
        # 주제 일치성 평가
        topic_prompt = f"다음 문장이 '{meeting_topic}' 주제와 얼마나 관련이 있는지 1-10점으로 평가해주세요: {text}"
        topic_score = self._get_llm_score(topic_prompt)
        
        # 신규성 평가
        novelty_prompt = f"다음 문장이 이전에 언급된 내용과 얼마나 다른지 1-10점으로 평가해주세요: {text}"
        novelty_score = self._get_llm_score(novelty_prompt)
        
        # 점수 저장
        self.scores[speaker]["topic_relevance"].append(topic_score)
        self.scores[speaker]["novelty"].append(novelty_score)
        self.scores[speaker]["contribution"] += 1
        
        # Redis에 결과 저장
        data = {
            "text": text,
            "speaker": speaker,
            "topic_score": topic_score,
            "novelty_score": novelty_score,
            "timestamp": time.time()
        }
        self.redis_client.rpush("evaluation_queue", json.dumps(data))
        
    def _get_llm_score(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_length=100,
            num_return_sequences=1,
            temperature=0.7
        )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 응답에서 점수 추출 (1-10 사이의 숫자)
        try:
            score = int(''.join(filter(str.isdigit, response)))
            return min(max(score, 1), 10)
        except:
            return 5  # 기본값
            
    def get_speaker_stats(self):
        stats = {}
        for speaker, scores in self.scores.items():
            stats[speaker] = {
                "avg_topic_relevance": sum(scores["topic_relevance"]) / len(scores["topic_relevance"]),
                "avg_novelty": sum(scores["novelty"]) / len(scores["novelty"]),
                "contribution_ratio": scores["contribution"] / sum(s["contribution"] for s in self.scores.values())
            }
        return stats
        
    def run(self):
        while True:
            # Redis에서 새로운 텍스트 가져오기
            data = self.redis_client.blpop("transcription_queue", timeout=1)
            if data:
                _, value = data
                text_data = json.loads(value)
                topic = self.meeting_topic or text_data.get("meeting_topic", "")
                self.evaluate_sentence(
                    text_data.get("text", ""),
                    text_data.get("speaker", -1),
                    topic
                )