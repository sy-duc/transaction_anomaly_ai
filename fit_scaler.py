import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


# Đọc dữ liệu huấn luyện
df = pd.read_csv("data/train.csv")
X = df.drop(columns=["Class", "Time"])

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
scaler.fit(X)

# Lưu trữ scaler
joblib.dump(scaler, "artifacts/scaler.pkl")

print("Scaler saved.")
