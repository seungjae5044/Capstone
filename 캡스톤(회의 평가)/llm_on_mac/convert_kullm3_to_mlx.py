from transformers import AutoModelForCausalLM, AutoTokenizer
import mlx.core as mx
from mlx import nn
import os
import json

MODEL_ID = "nlpai-lab/KULLM3"
OUTPUT_DIR = "kullm3-mlx"

# 1. 모델과 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="auto")

# 2. 토크나이저 저장 (MLX는 JSON만 인식)
tok_path = os.path.join(OUTPUT_DIR, "tokenizer.json")
tokenizer.save_pretrained(OUTPUT_DIR)
if not os.path.exists(tok_path):
    raise RuntimeError("tokenizer.json이 저장되지 않았습니다.")

# 3. 텐서만 추출해서 저장
weights = {}
for name, param in model.named_parameters():
    weights[name] = mx.array(param.detach().cpu().numpy())
mx.savez(os.path.join(OUTPUT_DIR, "model.npz"), **weights)

# 4. 간단한 config 저장
with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
    json.dump(model.config.to_dict(), f)

print(f"✅ 모델 변환 완료: {OUTPUT_DIR}")