"""
Baseline: classify toxicity with GPT-5.4-mini using a simple prompt.
Establishes the reference F1 that our fine-tuned model aims to beat.
Measured on baseline_sample.parquet (1000 comments, 90/10 ratio).
"""
import os
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = "gpt-5.4-mini"

# Minimal prompt — turned out to beat the few-shot version (see script 11)
SYSTEM_PROMPT = (
    "You are a content moderation classifier. "
    "Classify the comment as toxic or clean. "
    'Answer with one word: "toxic" or "clean".'
)


def classify(text, retries=3):
    """Send one comment to GPT, return 1 (toxic) or 0 (clean)."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f'Comment: "{text[:4000]}"'},
                ],
                # GPT-5 are reasoning models: need high token budget for reasoning
                max_completion_tokens=2000,
            )
            answer = resp.choices[0].message.content.strip().lower()
            # Parse: substring check handles "toxic", "toxic.", etc.
            return 1 if "toxic" in answer else 0
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            print(f"Error after {retries} tries: {e}")
            return None


def main():
    df = pd.read_parquet("data/baseline_sample.parquet")
    print(f"Classifying {len(df)} comments with {MODEL_NAME} (simple prompt)...")

    preds = [classify(t) for t in tqdm(df["comment_text"])]
    df["gpt_pred"] = preds
    df.to_parquet("data/baseline_predictions.parquet")

    valid = df.dropna(subset=["gpt_pred"])
    y_true = valid["any_toxic"].astype(int)
    y_pred = valid["gpt_pred"].astype(int)

    print("\n" + "=" * 45)
    print(f"{MODEL_NAME} baseline (simple prompt):")
    print("=" * 45)
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1:        {f1_score(y_true, y_pred, zero_division=0):.3f}")
    print("\n" + classification_report(
        y_true, y_pred, target_names=["clean", "toxic"], zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()