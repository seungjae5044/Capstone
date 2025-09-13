# Fix OpenMP issues
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from typing import List, Dict, Tuple

class MeetingEvaluator:
    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B"):
        """
        Initialize the meeting evaluator with Qwen model
        """
        # Check for MPS availability
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using CUDA")
        else:
            self.device = torch.device("cpu")
            print("Using CPU")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type != "cpu" else torch.float32,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)
        self.model.eval()
    
    def create_evaluation_prompt(self, meeting_topic: str, previous_statements: List[str], current_statement: str, user_id: str) -> str:
        """
        Create English prompt for sentence evaluation with few-shot examples
        """
        previous_context = "\n".join([f"- {stmt}" for stmt in previous_statements[-5:]])  # Last 5 statements for context
        
        prompt = f"""You are an AI assistant that evaluates meeting statements. Respond with ONLY two numbers separated by a comma: topic_relevance,novelty

Examples:
Meeting Topic: Mobile App Development
Statement: "We should optimize the app loading speed"
Response: 9,8

Meeting Topic: Mobile App Development  
Statement: "What did you have for lunch?"
Response: 1,9

Meeting Topic: Mobile App Development
Statement: "The loading speed issue was already mentioned earlier"
Response: 8,2

Meeting Topic: Mobile App Development
Statement: "We could add push notifications to increase engagement"
Response: 9,9

Now evaluate:
Meeting Topic: {meeting_topic}

Previous statements:
{previous_context}

Current statement:
User {user_id}: "{current_statement}"

Response format: topic_relevance,novelty (just the two numbers)
Response:"""
        return prompt
    
    def evaluate_statement(self, meeting_topic: str, previous_statements: List[str], current_statement: str, user_id: str) -> Dict:
        """
        Evaluate a single statement using the LLM
        """
        prompt = self.create_evaluation_prompt(meeting_topic, previous_statements, current_statement, user_id)
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        print(f"Model response: {response}")  # Debug output
        
        try:
            # Look for two numbers separated by comma
            response_clean = response.strip()
            
            # Try to find pattern like "8,7" or "topic_relevance: 8, novelty: 7"
            import re
            
            # Pattern 1: Just two numbers with comma
            pattern1 = r'(\d+)\s*,\s*(\d+)'
            match = re.search(pattern1, response_clean)
            
            if match:
                topic_relevance = int(match.group(1))
                novelty = int(match.group(2))
                
                # Clamp values to 1-10 range
                topic_relevance = max(1, min(10, topic_relevance))
                novelty = max(1, min(10, novelty))
                
                return {
                    "topic_relevance": topic_relevance,
                    "novelty": novelty,
                    "explanation": f"Parsed from response: {response_clean}"
                }
            
            # Fallback: try to extract any numbers
            numbers = re.findall(r'\d+', response_clean)
            if len(numbers) >= 2:
                topic_relevance = max(1, min(10, int(numbers[0])))
                novelty = max(1, min(10, int(numbers[1])))
                
                return {
                    "topic_relevance": topic_relevance,
                    "novelty": novelty,
                    "explanation": f"Extracted numbers from response: {response_clean}"
                }
                
        except Exception as e:
            print(f"Parsing error: {e}")
            
        return self._fallback_evaluation(response)

    
    def _fallback_evaluation(self, response: str) -> Dict:
        """
        Fallback evaluation when JSON parsing fails
        """
        # Simple heuristic based on response content
        topic_score = 7 if any(word in response.lower() for word in ['relevant', 'related', 'topic']) else 5
        novelty_score = 7 if any(word in response.lower() for word in ['new', 'novel', 'different']) else 5
        
        return {
            "topic_relevance": topic_score,
            "novelty": novelty_score,
            "explanation": f"Fallback evaluation based on response: {response[:100]}..."
        }


def create_mock_meeting_data():
    meeting_topic = "새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안"
    
    statements = [
        {"user_id": "USER001", "statement": "이번 분기에 출시할 새로운 기능에 대해 논의해보겠습니다."},
        {"user_id": "USER002", "statement": "사용자 피드백을 보니 앱 로딩 속도가 너무 느리다는 의견이 많았습니다."},
        {"user_id": "USER003", "statement": "푸시 알림 기능을 개선해서 사용자 참여도를 높이면 어떨까요?"},
        {"user_id": "USER001", "statement": "앱 성능 최적화가 우선순위가 높다고 생각합니다."},
        {"user_id": "USER004", "statement": "어제 점심 메뉴가 정말 맛있었어요."},
        {"user_id": "USER002", "statement": "UI/UX 디자인도 전반적으로 개선이 필요한 것 같습니다."},
        {"user_id": "USER003", "statement": "다크모드 기능을 추가하면 사용자들이 좋아할 것 같아요."},
        {"user_id": "USER005", "statement": "로딩 속도 문제는 이미 앞서 언급되었지만, 구체적인 해결 방안을 찾아야 합니다."},
        {"user_id": "USER004", "statement": "소셜 로그인 기능을 통해 회원가입 절차를 간소화하면 좋겠습니다."},
        {"user_id": "USER001", "statement": "사용자 데이터 분석을 통해 가장 많이 사용되는 기능을 파악해야 합니다."}
    ]
    
    return meeting_topic, statements

def main():

    print("Initializing Meeting Evaluator...")
    evaluator = MeetingEvaluator()
    
    print("Creating mock meeting data...")
    meeting_topic, statements = create_mock_meeting_data()
    
    print(f"Meeting Topic: {meeting_topic}")
    print("\nEvaluating statements...\n")
    
    previous_statements = []
    
    for i, stmt_data in enumerate(statements):
        user_id = stmt_data["user_id"]
        statement = stmt_data["statement"]
        
        print(f"Statement {i+1} - {user_id}: {statement}")
        
        evaluation = evaluator.evaluate_statement(
            meeting_topic, 
            previous_statements, 
            statement, 
            user_id
        )
        
        print(f"Topic Relevance: {evaluation.get('topic_relevance', 'N/A')}/10")
        print(f"Novelty: {evaluation.get('novelty', 'N/A')}/10")
        print(f"Explanation: {evaluation.get('explanation', 'N/A')}")
        print("-" * 50)
        
        previous_statements.append(statement)

if __name__ == "__main__":
    main()