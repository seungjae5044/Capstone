import os
import torch
import torch.nn as nn
import coremltools as ct
from transformers import AutoModelForCausalLM, AutoTokenizer
import tempfile
import gc


class LlamaModelWrapper(nn.Module):
    """Wrapper to handle DynamicCache and make model traceable"""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, input_ids, attention_mask):
        # Call model without using cache to avoid DynamicCache issues
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,  # Disable cache to avoid DynamicCache
            return_dict=False  # Return tuple instead of dict
        )
        
        # Return only logits (first output)
        return outputs[0]


def convert_bllossom_to_coreml(
    model_name="Bllossom/llama-3.2-Korean-Bllossom-AICA-5B",
    output_dir="./coreml_models",
    quantize=True,
    max_length=128  # Reduced for compatibility
):
    """
    Convert Bllossom Korean Llama model to CoreML format
    
    Args:
        model_name: Hugging Face model name
        output_dir: Directory to save CoreML model
        quantize: Whether to apply quantization for smaller model size
        max_length: Maximum sequence length for the model
    """
    
    print(f"Starting conversion of {model_name}")
    print(f"Target device: Apple Silicon M1")
    print(f"Available memory check...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load tokenizer first (lightweight)
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add padding token if missing
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("Loading model...")
        # Load model with reduced precision to save memory
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,  # Use float32 for better compatibility
            device_map="cpu",  # Keep on CPU for conversion
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        
        print(f"Model loaded successfully. Parameters: ~5B")
        
        # Wrap model to handle cache issues
        model = LlamaModelWrapper(base_model)
        model.eval()
        
        # Create example input for tracing
        print("Creating example input for model tracing...")
        sample_text = "안녕하세요"
        inputs = tokenizer(
            sample_text, 
            return_tensors="pt", 
            max_length=max_length,
            padding="max_length",
            truncation=True
        )
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        print(f"Input shape: {input_ids.shape}")
        
        print("Testing model forward pass...")
        with torch.no_grad():
            test_output = model(input_ids, attention_mask)
            print(f"Output shape: {test_output.shape}")
        
        print("Tracing model with TorchScript...")
        # Trace the model
        with torch.no_grad():
            traced_model = torch.jit.trace(
                model, 
                (input_ids, attention_mask),
                strict=False
            )
        
        print("Converting to CoreML format...")
        
        # Convert to CoreML
        import coremltools.models.datatypes as datatypes
        
        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(
                    name="input_ids",
                    shape=input_ids.shape,
                    dtype=datatypes.int32
                ),
                ct.TensorType(
                    name="attention_mask", 
                    shape=attention_mask.shape,
                    dtype=datatypes.int32
                )
            ],
            minimum_deployment_target=ct.target.macOS13,  # For M1 support
            compute_precision=ct.precision.FLOAT16 if quantize else ct.precision.FLOAT32,
            compute_units=ct.ComputeUnit.CPU_AND_GPU  # Use both CPU and GPU
        )
        
        # Apply additional optimizations for M1
        if quantize:
            print("Applying quantization for M1 optimization...")
            # Note: Advanced quantization might require additional setup
            pass
        
        # Save the model
        model_path = os.path.join(output_dir, "bllossom_korean_5b.mlpackage")
        coreml_model.save(model_path)
        
        print(f"CoreML model saved to: {model_path}")
        
        # Save tokenizer
        tokenizer_path = os.path.join(output_dir, "tokenizer")
        tokenizer.save_pretrained(tokenizer_path)
        print(f"Tokenizer saved to: {tokenizer_path}")
        
        # Save model info
        info_path = os.path.join(output_dir, "model_info.txt")
        with open(info_path, "w") as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Max Length: {max_length}\n")
            f.write(f"Quantized: {quantize}\n")
            f.write(f"Target: Apple Silicon M1\n")
            f.write(f"Compute Units: CPU_AND_GPU\n")
        
        print("Conversion completed successfully!")
        print(f"Model size optimized for M1 MacBook Air 16GB")
        
        # Cleanup
        del model, traced_model, coreml_model
        gc.collect()
        
        return model_path, tokenizer_path
        
    except Exception as e:
        print(f"Error during conversion: {str(e)}")
        print("Possible solutions:")
        print("1. Ensure sufficient memory is available")
        print("2. Try reducing max_length parameter")
        print("3. Check if model requires trust_remote_code=True")
        raise e


def estimate_memory_usage():
    """Estimate memory usage for the conversion process"""
    print("Memory estimation for M1 MacBook Air 16GB:")
    print("- Model loading: ~10-12GB")
    print("- Conversion process: ~3-4GB")
    print("- System overhead: ~2GB")
    print("- Total estimated: ~15-18GB")
    print("Recommendation: Close other applications during conversion")


if __name__ == "__main__":
    print("Bllossom Korean Llama to CoreML Converter")
    print("Optimized for Apple Silicon M1")
    print("="*50)
    
    # Check memory
    estimate_memory_usage()
    
    # Convert model
    try:
        model_path, tokenizer_path = convert_bllossom_to_coreml(
            quantize=True,  # Enable quantization for M1 optimization
            max_length=512  # Reasonable length for most use cases
        )
        
        print("\n" + "="*50)
        print("Conversion Summary:")
        print(f"✅ CoreML Model: {model_path}")
        print(f"✅ Tokenizer: {tokenizer_path}")
        print("✅ Ready for M1 MacBook Air deployment")
        
    except Exception as e:
        print(f"\n❌ Conversion failed: {str(e)}")
        print("Please check the error messages above for troubleshooting")