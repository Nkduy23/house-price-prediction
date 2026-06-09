# 📦 Libraries — Các thư viện Python trong Project

---

## 1. pandas
**Dùng để:** Xử lý và phân tích dữ liệu dạng bảng (tabular data)

```python
import pandas as pd

df = pd.read_csv("data.csv")   # đọc file CSV
df.head()                       # xem 5 dòng đầu
df.describe()                   # thống kê cơ bản
df["Price"].mean()              # tính trung bình
df.dropna()                     # xóa dòng có missing value
```

**Tương tự:** Excel, nhưng mạnh hơn và có thể xử lý hàng triệu dòng.

---

## 2. numpy
**Dùng để:** Tính toán số học, làm việc với mảng (arrays) và ma trận.

```python
import numpy as np

arr = np.array([1, 2, 3, 4])
arr.mean()          # 2.5
arr.std()           # độ lệch chuẩn
np.sqrt(arr)        # căn bậc hai
arr.reshape(2, 2)   # đổi hình dạng mảng
```

**Vai trò trong project:** Hỗ trợ tính toán bên trong pandas và scikit-learn.

---

## 3. scikit-learn
**Dùng để:** Machine Learning — train model, xử lý dữ liệu, đánh giá.

Module chính dùng trong project:

| Module | Dùng để |
|--------|---------|
| `sklearn.linear_model.LinearRegression` | Train model hồi quy tuyến tính |
| `sklearn.ensemble.RandomForestRegressor` | Train Random Forest |
| `sklearn.model_selection.train_test_split` | Chia train/test |
| `sklearn.preprocessing.StandardScaler` | Chuẩn hóa features |
| `sklearn.metrics.mean_absolute_error` | Tính MAE |
| `sklearn.metrics.root_mean_squared_error` | Tính RMSE |
| `sklearn.metrics.r2_score` | Tính R² |
| `sklearn.datasets.fetch_california_housing` | Load dataset mẫu |

---

## 4. matplotlib
**Dùng để:** Vẽ biểu đồ cơ bản.

```python
import matplotlib.pyplot as plt

plt.scatter(x, y)           # scatter plot
plt.bar(categories, values) # bar chart
plt.plot(x, y)              # line chart
plt.savefig("chart.png")    # lưu ra file
plt.show()                  # hiện lên màn hình
```

---

## 5. seaborn
**Dùng để:** Vẽ biểu đồ đẹp hơn matplotlib, tích hợp tốt với pandas.

```python
import seaborn as sns

sns.heatmap(df.corr())          # correlation heatmap
sns.histplot(df["Price"])       # histogram
sns.boxplot(x="col", data=df)   # boxplot
```

**Trong project này:** Dùng để vẽ correlation heatmap trong EDA (notebooks).

---

## 6. joblib
**Dùng để:** Lưu và load model ML ra file (serialization).

```python
import joblib

# Lưu model
joblib.dump(model, "model.pkl")

# Load model lại
model = joblib.load("model.pkl")
```

**Tại sao không dùng pickle?**  
joblib nhanh hơn với các object lớn như numpy arrays (phổ biến trong ML).

---

## 7. StandardScaler (từ scikit-learn)

**Dùng để:** Chuẩn hóa features về cùng scale.

**Công thức:**
```
X_scaled = (X - mean) / std
```

**Tại sao cần?**  
Nếu Feature A có giá trị 1–5 và Feature B có giá trị 1,000–100,000,
model sẽ bị bias về Feature B. Scaling giúp cả hai về cùng tầm quan trọng.

**Lưu ý quan trọng:**  
- Chỉ `fit` trên **train set**
- `transform` cả train lẫn test
- Không được `fit` trên test set → sẽ gây **data leakage**
