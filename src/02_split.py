"""
Step 2: build the train/validation/test split (saved to data/).
Uses stratification to keep the ~10.2% toxic ratio in every split,
and carves out a 1000-row baseline sample from the test set for fair comparison.
Run: python src/02_split.py
"""
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd
import os

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
SEED = 42


def main():
    os.makedirs("data", exist_ok=True)

    print("Loading Jigsaw...")
    df = load_dataset(
        "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        split="train",
    ).to_pandas()

    # Binary label
    df["any_toxic"] = df[LABEL_COLS].max(axis=1)

    # Two-stage split (80/10/10) with stratification to preserve class ratio
    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df["any_toxic"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["any_toxic"], random_state=SEED
    )

    print(f"\nTrain:      {len(train_df):,} ({100 * train_df['any_toxic'].mean():.2f}% toxic)")
    print(f"Validation: {len(val_df):,} ({100 * val_df['any_toxic'].mean():.2f}% toxic)")
    print(f"Test:       {len(test_df):,} ({100 * test_df['any_toxic'].mean():.2f}% toxic)")
    print("(All three should be ~10.2% -> stratification worked)")

    # Save splits
    train_df.to_parquet("data/train.parquet")
    val_df.to_parquet("data/val.parquet")
    test_df.to_parquet("data/test.parquet")

    # Baseline sample: 1000 rows from test, same 90/10 ratio, used to compare all models
    baseline_sample, _ = train_test_split(
        test_df, train_size=1000, stratify=test_df["any_toxic"], random_state=SEED
    )
    baseline_sample.reset_index(drop=True).to_parquet("data/baseline_sample.parquet")

    print("\nSaved to data/:")
    print("  train.parquet, val.parquet, test.parquet, baseline_sample.parquet")
    print(f"Baseline sample: 1000 rows ({baseline_sample['any_toxic'].sum()} toxic)")


if __name__ == "__main__":
    main()