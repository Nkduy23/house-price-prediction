"""
data_loader.py
--------------
Load dataset và kiểm tra thông tin cơ bản.
Dataset: California Housing (sklearn built-in)
  - Lần đầu chạy: sklearn tự download (~1MB), cần internet
  - Các lần sau: dùng cache local (~/.sklearn/...)
"""

import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_data() -> pd.DataFrame:
    """Load California Housing dataset và trả về DataFrame."""
    print("[1/5] Loading dataset...")
    print("      (Lần đầu chạy sẽ download ~1MB từ internet...)")
    raw = fetch_california_housing(as_frame=True)
    df = raw.frame  # đã gồm cả cột target 'MedHouseVal'
    df.rename(columns={"MedHouseVal": "Price"}, inplace=True)
    print(f"      ✓ Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """In thông tin tổng quan về dataset."""
    print("\n--- Dataset Info ---")
    print(df.dtypes)
    print("\n--- First 5 rows ---")
    print(df.head())
    print("\n--- Basic Statistics ---")
    print(df.describe().round(2))
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "  No missing values ✓")


if __name__ == "__main__":
    df = load_data()
    inspect_data(df)
