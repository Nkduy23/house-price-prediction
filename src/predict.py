"""
predict.py
----------
Dùng model đã train để dự đoán giá nhà từ input thực tế.
Chạy: python src/predict.py
"""

import numpy as np
from src.model import load_model


def get_user_input() -> np.ndarray:
    """Nhập thông tin căn nhà từ bàn phím."""
    print("\n=== Nhập thông tin căn nhà ===")
    print("(California Housing dataset — giá tính theo $100,000)\n")

    fields = [
        ("MedInc",              "Thu nhập trung bình khu vực (ví dụ: 5.0)",   5.0),
        ("HouseAge",            "Tuổi ngôi nhà - số năm (ví dụ: 20)",         20.0),
        ("AveRooms",            "Số phòng trung bình (ví dụ: 5.5)",            5.5),
        ("AveBedrms",           "Số phòng ngủ trung bình (ví dụ: 1.0)",        1.0),
        ("Population",          "Dân số khu vực (ví dụ: 1000)",             1000.0),
        ("AveOccup",            "Số người/hộ gia đình (ví dụ: 3.0)",           3.0),
        ("Latitude",            "Vĩ độ (ví dụ: 34.0)",                        34.0),
        ("Longitude",           "Kinh độ (ví dụ: -118.0)",                  -118.0),
        # 2 engineered features (tự tính)
    ]

    values = []
    for name, prompt, default in fields:
        raw = input(f"  {prompt} [{default}]: ").strip()
        values.append(float(raw) if raw else default)

    # Tính engineered features
    ave_rooms, ave_occup, population, house_age = values[2], values[5], values[4], values[1]
    rooms_per_hh   = ave_rooms / ave_occup
    pop_per_hh     = population / house_age if house_age > 0 else 0
    values.extend([rooms_per_hh, pop_per_hh])

    return np.array(values).reshape(1, -1)


def predict(model_path: str = "outputs/model.pkl", scaler_path: str = "outputs/scaler.pkl"):
    """Load model và dự đoán giá."""
    import joblib
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    X = get_user_input()
    X_scaled = scaler.transform(X)
    price = model.predict(X_scaled)[0]

    print(f"\n  ✅ Giá dự đoán: ${price * 100_000:,.0f}  (~${price:.2f} × $100k)")


if __name__ == "__main__":
    predict()
