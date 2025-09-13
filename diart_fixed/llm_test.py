from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 모델과 토크나이저 로드
model_name = "Bllossom/llama-3.2-Korean-Bllossom-3B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # 메모리 절약
    device_map="auto",  # M1 GPU 자동 활용
    low_cpu_mem_usage=True
)

# 채팅 함수
def chat(message, max_length=512):
    # 입력 토큰화
    inputs = tokenizer.encode(message, return_tensors="pt").to('mps')
    
    # 생성
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 결과 디코딩
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response[len(message):]  # 입력 부분 제거

# 사용 예시
question = "안녕하세요!"
answer = chat(question)
print(f"질문: {question}")
print(f"답변: {answer}")