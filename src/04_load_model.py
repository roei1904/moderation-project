"""
Step 3: smoke-test model loading (before any training).
Loads Qwen 2.5 1.5B in 4-bit, checks it fits in GPU memory,
and verifies it can generate text. Just confirms the setup works.
Run: python src/04_load_model.py
"""
import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# 4-bit quantization config (the Q in QLoRA) — compresses the model to fit 8GB VRAM
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,  # extra compression to save memory
)

print(f"Loading tokenizer for {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)

print("Loading model in 4-bit (downloads ~2GB the first time)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    token=HF_TOKEN,
)

# Check 1: GPU memory footprint
mem = torch.cuda.memory_allocated() / 1e9
print(f"\nGPU memory used by model: {mem:.2f} GB")

# Check 2: the model can generate text
print("\nTesting generation...")
messages = [
    {"role": "system", "content": "You are a helpful assistant. Answer in one short sentence."},
    {"role": "user", "content": "What is content moderation?"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)
response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

print(f"\nModel response: {response}")
print("\n=== SUCCESS: model loaded and works on GPU ===")