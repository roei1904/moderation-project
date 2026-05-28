"""
Give GPT a fair chance: compare 3 prompts (simple, definition, chain-of-thought).
A late experiment that revisits the baseline to ensure GPT got its best shot.
Result: best prompt is 'simple' at F1 = 0.674 — still well below our Qwen (0.821).
Finding: fancier prompts hurt here (more "definitions" made GPT more trigger-happy).
"""
import os
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = "gpt-5.4-mini"

# ===== The three prompts to compare =====
PROMPT_SIMPLE = (
    "You are a content moderation classifier. "
    'Classify the comment as toxic or clean. Answer with one word: "toxic" or "clean".'
)

PROMPT_DEFINITION = """You are a content moderation classifier.

TOXIC = comments that attack, demean, threaten, or express hatred toward \
a person or group (insults, threats, identity-based hate, severe hostility).
CLEAN = everything else, including profanity used casually without \
targeting anyone (e.g. "this is damn good work").

Answer with exactly one word: "toxic" or "clean"."""

PROMPT_COT = """You are a content moderation classifier. For each comment, \
briefly identify the target and intent, then classify.

Format your response exactly as:
TARGET: [who/what is addressed, if any]
INTENT: [attack / criticism / neutral / positive]
ANSWER: toxic or clean"""

PROMPTS = {
    "simple": PROMPT_SIMPLE,
    "definition": PROMPT_DEFINITION,
    "cot": PROMPT_COT,
}


def classify(text, system_prompt, retries=3):
    """Send one comment to GPT, return 1 (toxic) or 0 (clean)."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f'Comment: "{text[:4000]}"'},
                ],
                max_completion_tokens=2000,  # GPT-5 reasoning models need headroom
            )
            answer = resp.choices[0].message.content.strip().lower()
            # Same parse for all prompts (works for COT too: "...ANSWER: toxic")
            return 1 if "toxic" in answer else 0
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            print(f"Error after {retries} tries: {e}")
            return None


def evaluate(name, system_prompt, df):
    print(f"\n--- Running prompt: '{name}' ---")
    preds = [classify(t, system_prompt) for t in tqdm(df["comment_text"])]
    df[f"gpt_{name}"] = preds
    valid = df.dropna(subset=[f"gpt_{name}"])
    y_true = valid["any_toxic"].astype(int)
    y_pred = valid[f"gpt_{name}"].astype(int)
    return {
        "name": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred),
    }


def main():
    df = pd.read_parquet("data/baseline_sample.parquet")
    print(f"Comparing {len(PROMPTS)} prompts on {len(df)} comments with {MODEL_NAME}")

    results = [evaluate(name, prompt, df) for name, prompt in PROMPTS.items()]
    df.to_parquet("data/gpt_prompt_comparison.parquet")

    print("\n" + "=" * 55)
    print(f"GPT PROMPT COMPARISON ({MODEL_NAME}):")
    print("=" * 55)
    print(f"{'prompt':<14}{'F1':<8}{'Precision':<12}{'Recall':<8}")
    print("-" * 55)
    for r in results:
        print(f"{r['name']:<14}{r['f1']:<8.3f}{r['precision']:<12.3f}{r['recall']:<8.3f}")
    print("=" * 55)

    best = max(results, key=lambda r: r["f1"])
    print(f"\nBest GPT prompt: '{best['name']}' with F1 = {best['f1']:.3f}")
    print(f"Confusion Matrix (best):\n{best['cm']}")


if __name__ == "__main__":
    main()