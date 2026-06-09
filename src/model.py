"""
model.py
--------
Định nghĩa và train các ML model:
  1. Linear Regression  – baseline đơn giản, dễ giải thích
  2. Random Forest      – ensemble model, thường cho kết quả tốt hơn
"""

import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def train_linear_regression(X_train, y_train) -> LinearRegression:
    """Train Linear Regression model."""
    print("      Training Linear Regression...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("      ✓ Linear Regression done")
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 100) -> RandomForestRegressor:
    """
    Train Random Forest Regressor.
    n_estimators: số lượng cây quyết định (càng nhiều càng chính xác, càng chậm)
    """
    print(f"      Training Random Forest ({n_estimators} trees)...")
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1  # dùng toàn bộ CPU cores
    )
    model.fit(X_train, y_train)
    print("      ✓ Random Forest done")
    return model


def train_all_models(X_train, y_train) -> dict:
    """Train tất cả models và trả về dict {tên: model}."""
    print("[3/5] Training models...")
    models = {
        "Linear Regression": train_linear_regression(X_train, y_train),
        "Random Forest":     train_random_forest(X_train, y_train),
    }
    return models


def save_model(model, path: str = "outputs/model.pkl") -> None:
    """Lưu model tốt nhất ra file .pkl để dùng lại sau."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"      ✓ Model saved → {path}")


def load_model(path: str = "outputs/model.pkl"):
    """Load model đã lưu."""
    return joblib.load(path)
