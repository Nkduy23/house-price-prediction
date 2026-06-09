"""
evaluate.py
-----------
Đánh giá model bằng các metrics: MAE, RMSE, R².
Vẽ biểu đồ Predicted vs Actual và Feature Importance.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

matplotlib.use("Agg")  # non-interactive backend (không cần display)


def compute_metrics(model, X_test, y_test) -> dict:
    """Tính MAE, RMSE, R² cho một model."""
    y_pred = model.predict(X_test)
    return {
        "MAE":  mean_absolute_error(y_test, y_pred),
        "RMSE": root_mean_squared_error(y_test, y_pred),
        "R2":   r2_score(y_test, y_pred),
        "y_pred": y_pred,
    }


def evaluate_all(models: dict, X_test, y_test) -> dict:
    """Đánh giá tất cả models và in kết quả so sánh."""
    print("[4/5] Evaluating models...")
    results = {}
    print(f"\n  {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print("  " + "-" * 52)
    for name, model in models.items():
        r = compute_metrics(model, X_test, y_test)
        results[name] = r
        print(f"  {name:<25} {r['MAE']:>8.4f} {r['RMSE']:>8.4f} {r['R2']:>8.4f}")
    print()
    return results


def plot_predictions(results: dict, y_test, output_dir: str = "outputs") -> None:
    """Vẽ scatter plot: Actual vs Predicted cho từng model."""
    os.makedirs(output_dir, exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, results.items()):
        y_pred = r["y_pred"]
        ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue")
        mn, mx = y_test.min(), y_test.max()
        ax.plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect prediction")
        ax.set_xlabel("Actual Price ($100k)")
        ax.set_ylabel("Predicted Price ($100k)")
        ax.set_title(f"{name}\nR²={r['R2']:.4f}  RMSE={r['RMSE']:.4f}")
        ax.legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "predictions.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"      ✓ Chart saved → {path}")


def plot_feature_importance(model, feature_names: list, output_dir: str = "outputs") -> None:
    """Vẽ Feature Importance (chỉ hoạt động với Random Forest)."""
    if not hasattr(model, "feature_importances_"):
        return
    os.makedirs(output_dir, exist_ok=True)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(importances)), importances[indices], color="steelblue")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=35, ha="right")
    ax.set_title("Feature Importance (Random Forest)")
    ax.set_ylabel("Importance Score")
    plt.tight_layout()
    path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"      ✓ Feature importance chart saved → {path}")


def pick_best_model(models: dict, results: dict):
    """Chọn model có R² cao nhất."""
    best_name = max(results, key=lambda k: results[k]["R2"])
    print(f"      ★  Best model: {best_name} (R²={results[best_name]['R2']:.4f})")
    return best_name, models[best_name]
