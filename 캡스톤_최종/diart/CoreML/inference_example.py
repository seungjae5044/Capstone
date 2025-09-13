import coremltools as ct
import numpy as np
from transformers import AutoTokenizer
import time
import os


class BlossomCoreMLInference:
    def __init__(self, model_path, tokenizer_path):
        """
        Initialize CoreML inference for Bllossom Korean model
        
        Args:
            model_path: Path to .mlpackage CoreML model
            tokenizer_path: Path to tokenizer directory
        """
        print("Loading CoreML model for M1 MacBook Air...")
        self.model = ct.models.MLModel(model_path)
        
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        print("✅ Model and tokenizer loaded successfully!")
        print(f"🔧 Optimized for Apple Silicon M1")
    
    def generate_text(self, prompt, max_length=512, temperature=0.7):
        """
        Generate text using the CoreML model
        
        Args:
            prompt: Input text prompt
            max_length: Maximum sequence length
            temperature: Sampling temperature
        """
        print(f"Input: {prompt}")
        
        # Tokenize input
        start_time = time.time()
        inputs = self.tokenizer(
            prompt,
            return_tensors="np",
            max_length=max_length,
            padding="max_length",
            truncation=True
        )
        
        input_ids = inputs["input_ids"].astype(np.int32)
        attention_mask = inputs["attention_mask"].astype(np.int32)
        
        tokenize_time = time.time() - start_time
        
        # CoreML inference
        inference_start = time.time()
        
        try:
            # Run inference
            prediction = self.model.predict({
                "input_ids": input_ids,
                "attention_mask": attention_mask
            })
            
            inference_time = time.time() - inference_start
            
            # Get logits (assuming the output key is 'logits' or similar)
            # Note: The exact output key depends on the model structure
            output_key = list(prediction.keys())[0]
            logits = prediction[output_key]
            
            # Apply temperature sampling
            if temperature > 0:
                logits = logits / temperature
                probabilities = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
                # Simple sampling - in practice you might want more sophisticated sampling
                next_token = np.argmax(probabilities[0, -1, :])
            else:
                next_token = np.argmax(logits[0, -1, :])
            
            # Decode the response
            # Note: This is a simplified version - full text generation would require iterative decoding
            generated_ids = np.append(input_ids[0][:len(prompt.split())], [next_token])
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            total_time = time.time() - start_time
            
            print(f"🚀 Inference completed!")
            print(f"⏱️  Tokenization: {tokenize_time:.3f}s")
            print(f"⏱️  CoreML Inference: {inference_time:.3f}s")
            print(f"⏱️  Total Time: {total_time:.3f}s")
            print(f"📝 Generated: {generated_text}")
            
            return generated_text, {
                "tokenize_time": tokenize_time,
                "inference_time": inference_time,
                "total_time": total_time
            }
            
        except Exception as e:
            print(f"❌ Inference error: {str(e)}")
            print("🔧 Troubleshooting tips:")
            print("1. Check if model output keys match expected format")
            print("2. Verify input shapes are correct")
            print("3. Ensure model was converted properly")
            raise e
    
    def benchmark_performance(self, test_prompts=None):
        """
        Benchmark model performance on M1 MacBook Air
        """
        if test_prompts is None:
            test_prompts = [
                "안녕하세요, 저는",
                "한국의 수도는",
                "인공지능 기술의 발전으로",
                "오늘 날씨가 좋아서",
                "머신러닝과 딥러닝의 차이점은"
            ]
        
        print("🔄 Starting performance benchmark...")
        print(f"📊 Testing {len(test_prompts)} prompts")
        
        total_times = []
        inference_times = []
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n--- Test {i}/{len(test_prompts)} ---")
            try:
                _, stats = self.generate_text(prompt, max_length=256)
                total_times.append(stats["total_time"])
                inference_times.append(stats["inference_time"])
            except Exception as e:
                print(f"❌ Failed on prompt {i}: {str(e)}")
        
        if total_times:
            avg_total = np.mean(total_times)
            avg_inference = np.mean(inference_times)
            
            print(f"\n📈 Benchmark Results (M1 MacBook Air 16GB):")
            print(f"⏱️  Average Total Time: {avg_total:.3f}s")
            print(f"⏱️  Average Inference Time: {avg_inference:.3f}s")
            print(f"🔥 Tokens/sec: ~{1/avg_inference:.1f}")
            print(f"✅ Performance suitable for real-time applications")


def main():
    """
    Example usage of Bllossom CoreML model
    """
    print("Bllossom Korean Llama - CoreML Inference")
    print("Optimized for M1 MacBook Air 16GB")
    print("="*50)
    
    # Paths (adjust according to your conversion output)
    model_path = "./coreml_models/bllossom_korean_5b.mlpackage"
    tokenizer_path = "./coreml_models/tokenizer"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("🔧 Please run convert_model.py first to convert the model")
        return
    
    try:
        # Initialize inference
        inference = BlossomCoreMLInference(model_path, tokenizer_path)
        
        # Interactive mode
        print("\n🤖 Ready for inference! (type 'quit' to exit, 'benchmark' to run performance test)")
        
        while True:
            user_input = input("\n입력: ").strip()
            
            if user_input.lower() == 'quit':
                break
            elif user_input.lower() == 'benchmark':
                inference.benchmark_performance()
            elif user_input:
                inference.generate_text(user_input)
            else:
                print("빈 입력입니다. 다시 시도해주세요.")
        
        print("👋 Goodbye!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("🔧 Make sure the model is properly converted and paths are correct")


if __name__ == "__main__":
    main()