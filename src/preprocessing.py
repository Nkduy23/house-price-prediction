"""
preprocessing.py
----------------
Xử lý dữ liệu: missing values, feature engineering, scaling, train/test split.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Điền missing values bằng median (robust với outliers)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
            print(f"      Filled missing in '{col}' with median")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo thêm features có ý nghĩa từ các cột có sẵn."""
    df = df.copy()
    # Số phòng trung bình / hộ gia đình
    df["RoomsPerHousehold"] = df["AveRooms"] / df["AveOccup"]
    # Mật độ dân số (người / diện tích)
    df["PopulationPerHousehold"] = df["Population"] / df["HouseAge"]
    return df


def split_features_target(df: pd.DataFrame, target: str = "Price"):
    """Tách X (features) và y (target)."""
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Chuẩn hóa features bằng StandardScaler.
    Fit trên train, transform cả train lẫn test (tránh data leakage).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def preprocess(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Pipeline xử lý đầy đủ: missing → feature eng → split → scale."""
    print("[2/5] Preprocessing data...")

    df = handle_missing(df)
    df = feature_engineering(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"      ✓ Train: {len(X_train):,} samples | Test: {len(X_test):,} samples")

    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
    print("      ✓ Features scaled with StandardScaler")

    return X_train_sc, X_test_sc, y_train, y_test, scaler, list(X.columns)
