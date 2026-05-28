"""
Step 1: data exploration.
Loads the Jigsaw toxic-comment dataset, inspects class distribution,
derives a binary any_toxic label, and runs basic quality checks.
Run: python src/01_explore.py
"""
from datasets import load_dataset
import pandas as pd

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def main():
    print("Loading Jigsaw...")
    dataset = load_dataset(
        "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        split="train",
    )
    df = dataset.to_pandas()

    # --- Basic structure ---
    print(f"\nNumber of examples: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    # --- Per-class distribution ---
    print("\nPositive examples per class:")
    for col in LABEL_COLS:
        count = df[col].sum()
        print(f"  {col:15s}: {count:7,} ({100 * count / len(df):5.2f}%)")

    # --- Binary label: toxic if ANY category is flagged ---
    df["any_toxic"] = df[LABEL_COLS].max(axis=1)
    clean = (df["any_toxic"] == 0).sum()
    toxic = (df["any_toxic"] == 1).sum()
    print(f"\nClean:  {clean:7,} ({100 * clean / len(df):.1f}%)")
    print(f"Toxic:  {toxic:7,} ({100 * toxic / len(df):.1f}%)")

    # --- Quality checks ---
    print("\nQuality checks:")
    print(f"  Missing values: {df['comment_text'].isna().sum()}")
    print(f"  Duplicates:     {df['comment_text'].duplicated().sum()}")
    lengths = df["comment_text"].str.len()
    print(f"  Median length: {lengths.median():.0f} | 95th pct: {lengths.quantile(0.95):.0f}")

    print("\nExploration complete. Next: run 02_split.py")


if __name__ == "__main__":
    main()