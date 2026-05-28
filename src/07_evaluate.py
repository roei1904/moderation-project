"""
Evaluate the fine-tuned (90/10) model on the test set and compare to GPT.
Loads the base model in 4-bit and attaches the trained LoRA adapters.
Result: F1 = 0.821 vs GPT's 0.674.
"""
import os
from dotenv import load_dotenv
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from tqdm import tqdm

load_dotenv()

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "models/qwen-moderation-10k/final"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
# Load frozen base model, then attach the trained adapters on top
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()  # inference mode: disables dropout for stable predictions
print("Model + adapters loaded. Ready for inference.")

# Same prompt the model was trained on (NOT GPT's prompt)
SYSTEM_PROMPT = "You are a content moderation classifier. Classify the comment as toxic or clean."


@torch.no_grad()  # no gradients needed at inference — saves memory and time
def classify(text):
    """Run one comment through the model, return 1 (toxic) or 0 (clean)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text[:4000]},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=5,   # answer is one word
        do_sample=False,              # deterministic: always the most likely token
        pad_token_id=tokenizer.eos_token_id)
    prompt_len = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip().lower()
    return 1 if "toxic" in answer else 0


df = pd.read_parquet("data/baseline_sample.parquet")  # same test set as GPT
print(f"\nClassifying {len(df)} comments with our fine-tuned Qwen...")
preds = [classify(t) for t in tqdm(df["comment_text"])]
df["qwen_pred"] = preds
df.to_parquet("data/qwen_predictions.parquet")

y_true = df["any_toxic"].astype(int)
y_pred = df["qwen_pred"].astype(int)

print("\n" + "=" * 45)
print("Fine-tuned Qwen 2.5 1.5B (QLoRA, 90/10):")
print("=" * 45)
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
print(f"F1:        {f1_score(y_true, y_pred, zero_division=0):.3f}")
print("\n" + classification_report(
    y_true, y_pred, target_names=["clean", "toxic"], zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\n" + "=" * 45)
print("COMPARISON:")
print(f"  GPT-5.4-mini (best prompt):  F1 = 0.674")
print(f"  Our Qwen (QLoRA, 10K):       F1 = {f1_score(y_true, y_pred, zero_division=0):.3f}")
print("=" * 45)