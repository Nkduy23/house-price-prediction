"""
main.py
-------
Entry point — chạy toàn bộ ML pipeline:
  1. Load data
  2. Preprocess
  3. Train models
  4. Evaluate & visualize
  5. Save best model

Chạy: python main.py
"""

import joblib
import os
import sys

# Thêm root vào path để import src.*
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader   import load_data
from src.preprocessing import preprocess
from src.model         import train_all_models, save_model
from src.evaluate      import evaluate_all, plot_predictions, plot_feature_importance, pick_best_model


def main():
    print("=" * 55)
    print("   🏠  House Price Prediction — ML Pipeline")
    print("=" * 55)

    # 1. Load
    df = load_data()

    # 2. Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # 3. Train
    models = train_all_models(X_train, y_train)

    # 4. Evaluate
    results = evaluate_all(models, X_test, y_test)
    plot_predictions(results, y_test)
    plot_feature_importance(models["Random Forest"], feature_names)

    # 5. Save best model + scaler
    best_name, best_model = pick_best_model(models, results)
    print("[5/5] Saving...")
    save_model(best_model, "outputs/model.pkl")
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(scaler, "outputs/scaler.pkl")
    print("      ✓ Scaler saved → outputs/scaler.pkl")

    print("\n" + "=" * 55)
    print("   ✅  Pipeline complete!")
    print("   📊  Charts  → outputs/predictions.png")
    print("   📊          → outputs/feature_importance.png")
    print("   🤖  Model   → outputs/model.pkl")
    print("   🔢  Scaler  → outputs/scaler.pkl")
    print("   💡  Predict → python src/predict.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
