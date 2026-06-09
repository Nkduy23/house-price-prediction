# 🏠 House Price Prediction

Project Machine Learning đầu tiên — dự đoán giá nhà bằng Python và scikit-learn.

---

## 📁 Cấu trúc project

```
house-price-prediction/
│
├── src/
│   ├── data_loader.py      # Load & kiểm tra dataset
│   ├── preprocessing.py    # Xử lý dữ liệu, scale, split
│   ├── model.py            # Train Linear Regression & Random Forest
│   ├── evaluate.py         # Metrics (MAE, RMSE, R²) & biểu đồ
│   └── predict.py          # Dự đoán giá từ input thực tế
│
├── docs/
│   ├── metrics.md          # Giải thích MAE, RMSE, R²
│   ├── models.md           # Giải thích Linear Regression, Random Forest
│   └── libraries.md        # Giải thích các thư viện Python
│
├── outputs/                # Tự sinh ra sau khi chạy
│   ├── model.pkl           # Model tốt nhất đã train
│   ├── scaler.pkl          # StandardScaler đã fit
│   ├── predictions.png     # Biểu đồ Actual vs Predicted
│   └── feature_importance.png
│
├── data/                   # (Không cần — dataset tự download qua sklearn)
├── notebooks/              # EDA tùy chọn
├── main.py                 # Entry point — chạy toàn bộ pipeline
└── requirements.txt        # Danh sách thư viện
```

---

## ⚙️ Cài đặt

### 1. Tạo virtual environment (khuyến khích)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Cài thư viện
```bash
pip install -r requirements.txt
```

---

## 🚀 Chạy project

### Chạy toàn bộ ML pipeline
```bash
python main.py
```

Output mẫu:
```
=======================================================
   🏠  House Price Prediction — ML Pipeline
=======================================================
[1/5] Loading dataset...
      ✓ Loaded 20,640 rows × 9 columns
[2/5] Preprocessing data...
      ✓ Train: 16,512 samples | Test: 4,128 samples
      ✓ Features scaled with StandardScaler
[3/5] Training models...
      Training Linear Regression...
      ✓ Linear Regression done
      Training Random Forest (100 trees)...
      ✓ Random Forest done
[4/5] Evaluating models...

  Model                      MAE     RMSE       R²
  ----------------------------------------------------
  Linear Regression         0.5332  0.7456   0.5758
  Random Forest             0.3285  0.5009   0.8162

      ★  Best model: Random Forest (R²=0.8162)
[5/5] Saving...
      ✓ Model saved → outputs/model.pkl
      ✓ Scaler saved → outputs/scaler.pkl
=======================================================
   ✅  Pipeline complete!
=======================================================
```

### Dự đoán từ input thực tế
```bash
python src/predict.py
```

---

## 📊 Dataset

**California Housing Dataset** (built-in trong scikit-learn, không cần download)

| Feature          | Mô tả                                         |
|------------------|-----------------------------------------------|
| MedInc           | Thu nhập trung bình của khu vực               |
| HouseAge         | Tuổi trung bình của nhà                       |
| AveRooms         | Số phòng trung bình / hộ                      |
| AveBedrms        | Số phòng ngủ trung bình / hộ                  |
| Population       | Dân số khu vực                                |
| AveOccup         | Số người trung bình / hộ                      |
| Latitude         | Vĩ độ                                         |
| Longitude        | Kinh độ                                       |
| **Price (target)**| Giá nhà trung bình (đơn vị: $100,000)       |

**Kích thước:** 20,640 mẫu

---

## 📚 Tài liệu học

| File | Nội dung |
|------|----------|
| `docs/metrics.md`   | MAE, RMSE, R² là gì và khi nào dùng |
| `docs/models.md`    | Linear Regression vs Random Forest |
| `docs/libraries.md` | pandas, numpy, scikit-learn, matplotlib, joblib |

---

## 🧠 ML Pipeline

```
Raw Data
   ↓
Data Loading (data_loader.py)
   ↓
Preprocessing (preprocessing.py)
  - Handle missing values
  - Feature engineering
  - Train/Test split (80/20)
  - StandardScaler
   ↓
Model Training (model.py)
  - Linear Regression
  - Random Forest
   ↓
Evaluation (evaluate.py)
  - MAE / RMSE / R²
  - Actual vs Predicted chart
  - Feature Importance chart
   ↓
Save Best Model (outputs/)
   ↓
Predict New Data (predict.py)
```

---

## 📈 Kết quả mong đợi

| Model             | R² (ước tính) |
|-------------------|---------------|
| Linear Regression | ~0.58         |
| Random Forest     | ~0.82         |

Random Forest cho kết quả tốt hơn đáng kể do dữ liệu nhà đất có nhiều mối quan hệ **phi tuyến**.
