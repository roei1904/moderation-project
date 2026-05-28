"""
Quick sanity check on the split data: confirms column names, the binary
label values, and the class distribution before training.
Run: python src/05_check_data.py
"""
import pandas as pd

df = pd.read_parquet("data/train.parquet")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nFirst row:")
print(df.iloc[0].to_dict())
print("\nLabel distribution:")
print(df["any_toxic"].value_counts())