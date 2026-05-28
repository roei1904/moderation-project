"""
Experiment: train the same model on a BALANCED 50/50 dataset (vs 90/10 in 06).
Tests whether balancing improves recall. Result: recall 0.765 -> 0.980,
but precision drops (0.886 -> 0.568), so F1 falls to 0.719.
Lesson: balance is a precision/recall trade-off, not a free win.
Only ONE variable changes vs 06 (the class balance) — clean experiment.
"""
import os
from dotenv import load_dotenv
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

load_dotenv()

# ===== Part 1: BALANCED data (the only change from 06) =====
SAMPLE_PER_CLASS = 5000  # 5000 toxic + 5000 clean = 10K balanced
TEXT_COL = "comment_text"
LABEL_COL = "any_toxic"

df = pd.read_parquet("data/train.parquet")
# Sample each class separately, then shuffle (06 sampled randomly = 90/10)
toxic_df = df[df[LABEL_COL] == 1].sample(n=SAMPLE_PER_CLASS, random_state=42)
clean_df = df[df[LABEL_COL] == 0].sample(n=SAMPLE_PER_CLASS, random_state=42)
df = pd.concat([toxic_df, clean_df]).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Balanced sample: {len(df)} rows")
print(f"Label distribution:\n{df[LABEL_COL].value_counts()}")

SYSTEM_PROMPT = "You are a content moderation classifier. Classify the comment as toxic or clean."


def to_chat(row):
    label_word = "toxic" if row[LABEL_COL] == 1 else "clean"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row[TEXT_COL]},
            {"role": "assistant", "content": label_word},
        ]
    }


dataset = Dataset.from_list([to_chat(row) for _, row in df.iterrows()])

# Validation stays at natural 90/10 — it measures real-world performance
val_df = pd.read_parquet("data/val.parquet").sample(n=500, random_state=42).reset_index(drop=True)
val_dataset = Dataset.from_list([to_chat(row) for _, row in val_df.iterrows()])
print(f"Validation set: {len(val_dataset)} examples")

# ===== Part 2a: tokenizer + 4-bit config =====
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 256

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
print("Tokenizer loaded.")

# ===== Part 2b: load model in 4-bit =====
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
print(f"\nModel loaded. GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# ===== Part 2c: attach LoRA adapters =====
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ===== Part 3a: training config =====
training_args = SFTConfig(
    output_dir="models/qwen-balanced-10k",  # separate dir — don't overwrite the 90/10 model
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=100,
    per_device_eval_batch_size=4,
    save_strategy="epoch",
    bf16=True,
    max_length=MAX_LENGTH,
    report_to="none",
)
print("Training config ready.")

# ===== Part 3b: train =====
trainer = SFTTrainer(
    model=model, args=training_args,
    train_dataset=dataset, eval_dataset=val_dataset,
    processing_class=tokenizer,
)
print("\n=== Starting training ===")
trainer.train()
print("=== Training complete ===")
print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

trainer.save_model("models/qwen-balanced-10k/final")
print("Model saved to models/qwen-balanced-10k/final")