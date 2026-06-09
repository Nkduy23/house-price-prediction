# 🤖 Models — Các mô hình Machine Learning trong Project

---

## 1. Linear Regression (Hồi quy tuyến tính)

### Ý tưởng
Tìm một **đường thẳng** (hoặc siêu phẳng trong không gian nhiều chiều) khớp nhất với dữ liệu.

### Công thức
```
Price = w₁×Feature1 + w₂×Feature2 + ... + wₙ×Featureₙ + b
```
- `w` = trọng số (weight) — model tự học trong quá trình train
- `b` = bias (hệ số chặn)

### Ưu điểm
- ✅ Cực kỳ nhanh để train
- ✅ Dễ giải thích (xem hệ số w để biết feature nào quan trọng)
- ✅ Baseline tốt để so sánh

### Nhược điểm
- ❌ Chỉ capture được mối quan hệ tuyến tính
- ❌ Nhạy cảm với outliers
- ❌ Giả định dữ liệu phân phối chuẩn

### Dùng khi nào?
Khi cần model đơn giản, dễ giải thích, hoặc làm baseline.

---

## 2. Random Forest (Rừng ngẫu nhiên)

### Ý tưởng
Xây dựng **nhiều cây quyết định (Decision Trees)**, mỗi cây train trên một tập dữ liệu ngẫu nhiên khác nhau.
Kết quả cuối = **trung bình** của tất cả các cây (Ensemble Learning).

```
Prediction = Average(Tree₁, Tree₂, ..., Tree₁₀₀)
```

### Cơ chế hoạt động
1. Lấy mẫu ngẫu nhiên từ dataset (Bootstrap Sampling)
2. Mỗi cây chỉ dùng một tập features ngẫu nhiên tại mỗi node
3. Tổng hợp kết quả bằng cách lấy trung bình (regression) hoặc vote (classification)

### Ưu điểm
- ✅ Thường cho kết quả tốt hơn nhiều so với Linear Regression
- ✅ Không cần scale features
- ✅ Xử lý tốt với outliers và missing values
- ✅ Cung cấp Feature Importance
- ✅ Ít bị overfitting hơn Decision Tree đơn lẻ

### Nhược điểm
- ❌ Chậm hơn Linear Regression (phải train 100+ cây)
- ❌ Khó giải thích (black box)
- ❌ Tốn RAM với dataset lớn

### Hyperparameters quan trọng
| Param         | Mô tả                              | Default trong project |
|---------------|------------------------------------|-----------------------|
| n_estimators  | Số lượng cây                       | 100                   |
| max_depth     | Độ sâu tối đa mỗi cây             | None (không giới hạn) |
| random_state  | Seed để reproduce kết quả          | 42                    |
| n_jobs        | Số CPU cores dùng để train (-1=all)| -1                    |

---

## 3. So sánh hai Models

| Tiêu chí           | Linear Regression | Random Forest      |
|--------------------|-------------------|--------------------|
| Tốc độ train       | ⚡ Rất nhanh       | 🐢 Chậm hơn        |
| Độ chính xác       | Trung bình        | ✅ Tốt hơn nhiều   |
| Dễ giải thích      | ✅ Dễ             | ❌ Khó (black box) |
| Cần scale features | ✅ Có             | ❌ Không cần       |
| Feature Importance | ❌ Không          | ✅ Có              |
| Overfitting        | Thấp              | Trung bình         |

---

## 4. Khái niệm liên quan

### Overfitting (Quá khớp)
Model học thuộc dữ liệu train nhưng dự đoán kém trên dữ liệu mới.
→ Xảy ra khi model quá phức tạp.

### Underfitting (Khớp kém)
Model quá đơn giản, không capture được pattern trong dữ liệu.
→ MAE/RMSE cao ngay cả trên train set.

### Feature Importance
Chỉ số cho biết feature nào ảnh hưởng nhất đến dự đoán của Random Forest.
→ Xem biểu đồ `outputs/feature_importance.png` sau khi chạy.

### Train/Test Split
Chia dataset ra:
- **Train set (80%)**: model học từ đây
- **Test set (20%)**: đánh giá model trên dữ liệu chưa từng thấy

Tại sao cần tách? Để kiểm tra model có **thực sự học** hay chỉ **học thuộc** data.
