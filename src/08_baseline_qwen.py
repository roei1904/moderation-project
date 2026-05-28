"""
Ablation: measure RAW Qwen (no fine-tuning) on the test set.
Proves the training is what matters — raw Qwen scores only F1 = 0.250,
worse than GPT. After QLoRA the same model reaches 0.821.
Identical to 07 but WITHOUT attaching adapters.
"""
import os
from dotenv import load_dotenv
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from tqdm import tqdm

load_dotenv()

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
# Raw Qwen — NO adapters. This is the pre-training baseline.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16)
model.eval()
print("Raw Qwen loaded (NO adapters).")

SYSTEM_PROMPT = "You are a content moderation classifier. Classify the comment as toxic or clean."


@torch.no_grad()
def classify(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text[:4000]},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=5, do_sample=False,
        pad_token_id=tokenizer.eos_token_id)
    prompt_len = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip().lower()
    return 1 if "toxic" in answer else 0


df = pd.read_parquet("data/baseline_sample.parquet")
print(f"\nClassifying {len(df)} comments with RAW Qwen (no training)...")
preds = [classify(t) for t in tqdm(df["comment_text"])]
df["raw_qwen_pred"] = preds

y_true = df["any_toxic"].astype(int)
y_pred = df["raw_qwen_pred"].astype(int)

print("\n" + "=" * 45)
print("RAW Qwen 2.5 1.5B (NO fine-tuning):")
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
print("THE FULL STORY:")
print(f"  Raw Qwen (no training):   F1 = {f1_score(y_true, y_pred, zero_division=0):.3f}")
print(f"  GPT-5.4-mini (best):      F1 = 0.674")
print(f"  Our Qwen (QLoRA, 10K):    F1 = 0.821")
print("=" * 45)