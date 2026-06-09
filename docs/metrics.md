# 📏 Metrics — Các chỉ số đánh giá Model

Sau khi train xong, chúng ta cần biết model dự đoán **chính xác đến mức nào**.
Dưới đây là 3 chỉ số được dùng trong project này.

---

## 1. MAE — Mean Absolute Error (Sai số tuyệt đối trung bình)

**Công thức:**
```
MAE = (1/n) × Σ |y_actual - y_predicted|
```

**Ý nghĩa:**
Trung bình, model đang sai lệch bao nhiêu đơn vị so với giá thực tế.

**Ví dụ:**  
Nếu MAE = 0.5 → model dự đoán lệch trung bình $50,000 (vì giá tính theo $100k).

**Đặc điểm:**
- Dễ hiểu nhất trong 3 metrics
- Không bị ảnh hưởng quá nhiều bởi outliers
- Càng thấp càng tốt ✅

---

## 2. RMSE — Root Mean Squared Error (Căn bậc hai sai số bình phương trung bình)

**Công thức:**
```
RMSE = √( (1/n) × Σ (y_actual - y_predicted)² )
```

**Ý nghĩa:**
Tương tự MAE nhưng **phạt nặng hơn** với những sai số lớn (do bình phương).

**Ví dụ:**  
Nếu model đôi khi sai rất nhiều (outlier predictions), RMSE sẽ cao hơn MAE rõ rệt.

**Đặc điểm:**
- Nhạy cảm với outliers hơn MAE
- Dùng nhiều trong các bài toán hồi quy
- Cùng đơn vị với target (dễ so sánh)
- Càng thấp càng tốt ✅

---

## 3. R² — R-squared (Coefficient of Determination)

**Công thức:**
```
R² = 1 - (SS_residual / SS_total)
   = 1 - (Σ(y_actual - y_pred)²) / (Σ(y_actual - ȳ)²)
```

**Ý nghĩa:**
Model giải thích được bao nhiêu % **biến động** của giá nhà.

**Thang đo:**
| R²          | Đánh giá                      |
|-------------|-------------------------------|
| 1.0         | Perfect — dự đoán hoàn hảo    |
| 0.8 – 0.99  | Rất tốt                       |
| 0.6 – 0.8   | Tốt                           |
| 0.4 – 0.6   | Trung bình                    |
| < 0.4       | Kém — cần cải thiện           |
| ≤ 0          | Tệ hơn đoán bằng trung bình   |

**Đặc điểm:**
- Không có đơn vị (0 → 1)
- Dễ diễn giải theo phần trăm
- Càng gần 1 càng tốt ✅

---

## So sánh nhanh

| Metric | Đơn vị         | Nhạy với outlier | Ý nghĩa trực quan |
|--------|----------------|------------------|--------------------|
| MAE    | Cùng target    | Thấp             | Sai lệch trung bình |
| RMSE   | Cùng target    | Cao              | Sai lệch trung bình (phạt outlier) |
| R²     | Không có       | Trung bình       | % biến động giải thích được |
