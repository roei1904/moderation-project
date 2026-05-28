"""
Fine-tune Qwen 2.5 1.5B for toxicity classification using QLoRA.
Trains on 10K examples (natural 90/10 ratio) on a single RTX 4060 (8GB).
Result: F1 = 0.821 on the test set, beating the GPT baseline (0.674).
"""
import os
from dotenv import load_dotenv
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

load_dotenv()  # loads HF_TOKEN and OPENAI_API_KEY from .env

# ===== Part 1: data =====
SAMPLE_SIZE = 10000
TEXT_COL = "comment_text"
LABEL_COL = "any_toxic"

df = pd.read_parquet("data/train.parquet")
# Random sample with fixed seed for reproducibility (keeps natural 90/10 ratio)
df = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
print(f"Sampled {len(df)} rows")
print(f"Label distribution:\n{df[LABEL_COL].value_counts()}")

# Reframe classification as chat completion: model learns to output the label word
SYSTEM_PROMPT = "You are a content moderation classifier. Classify the comment as toxic or clean."


def to_chat(row):
    label_word = "toxic" if row[LABEL_COL] == 1 else "clean"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row[TEXT_COL]},
            {"role": "assistant", "content": label_word},  # the correct answer to learn
        ]
    }


records = [to_chat(row) for _, row in df.iterrows()]
dataset = Dataset.from_list(records)

# Validation set: kept at natural 90/10 since it measures real-world performance
val_df = pd.read_parquet("data/val.parquet").sample(n=500, random_state=42).reset_index(drop=True)
val_dataset = Dataset.from_list([to_chat(row) for _, row in val_df.iterrows()])
print(f"Validation set: {len(val_dataset)} examples")
print(f"\nExample formatted record:\n{dataset[0]}")

# ===== Part 2a: tokenizer + 4-bit config =====
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 256  # caps sequence length; attention memory grows O(n^2)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # Qwen has no pad token; reuse eos

# 4-bit quantization — the Q in QLoRA, cuts weight storage ~4x
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,  # compute in bf16 for accuracy
    bnb_4bit_use_double_quant=True,
)
print("Tokenizer loaded. Vocab size:", tokenizer.vocab_size)
print("Pad token:", tokenizer.pad_token)

# ===== Part 2b: load model in 4-bit =====
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)  # adapts a quantized model for training
model.config.use_cache = False  # disable KV-cache; conflicts with gradient checkpointing

mem = torch.cuda.memory_allocated() / 1e9
print(f"\nModel loaded in 4-bit. GPU memory: {mem:.2f} GB")

# ===== Part 2c: attach LoRA adapters =====
# Freeze the base model; train only small adapters (~1.18% of all params)
lora_config = LoraConfig(
    r=16,                  # adapter rank — higher = more capacity but more overfit risk
    lora_alpha=32,         # scaling factor, conventionally 2*r
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[       # attach to attention + feed-forward layers
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # shows trainable% (~1.18%)

# ===== Part 3a: training config =====
training_args = SFTConfig(
    output_dir="models/qwen-moderation-10k",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,    # effective batch = 2*8 = 16, low memory
    learning_rate=2e-4,               # standard LR for LoRA
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=100,                   # measure on validation periodically
    per_device_eval_batch_size=4,
    save_strategy="epoch",
    bf16=True,
    max_length=MAX_LENGTH,
    report_to="none",
)
print("Training config ready.")

# ===== Part 3b: train =====
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

print("\n=== Starting training ===")
trainer.train()
print("=== Training complete ===")

peak_mem = torch.cuda.max_memory_allocated() / 1e9
print(f"\nPeak GPU memory during training: {peak_mem:.2f} GB")

trainer.save_model("models/qwen-moderation-10k/final")
print("Model saved to models/qwen-moderation-10k/final")