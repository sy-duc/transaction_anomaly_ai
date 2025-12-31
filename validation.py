import torch
import joblib
import numpy as np
import json
from sklearn.metrics import recall_score
from torch.utils.data import DataLoader

from constants import DEVICE, BATCH_SIZE, INPUT_DIM
from dataset import FraudDataset
from model import FraudMLP


# Load scaler
scaler = joblib.load("artifacts/scaler.pkl")

# Tạo Dataset
val_ds = FraudDataset("data/val.csv", scaler)

# Tạo DataLoader
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# Khởi tạo model
model = FraudMLP(INPUT_DIM).to(DEVICE)
state_dict = torch.load("artifacts/model.pth", weights_only=True)
model.load_state_dict(state_dict)

# Chuyển đổi model sang chế độ đánh giá
model.eval()

all_probs, all_labels = [], []

with torch.no_grad():
    for X, y in val_loader:
        X, y = X.to(DEVICE), y.to(DEVICE).view(-1, 1)

        logits = model(X)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

# Gộp tất cả các dự đoán và nhãn lại
probs = np.vstack(all_probs).ravel()
labels = np.vstack(all_labels).ravel()

# Khởi tạo threshold mặc định ban đầu
best_threshold, best_recall = 0.5, 0

# Tìm kiếm ngưỡng tốt nhất
# Quét threshold từ 0.1 đến 0.9 với step 0.05 để tối ưu hóa
for t in np.arange(0.1, 0.9, 0.05):
    # Dự đoán nhãn
    preds = (probs >= t).astype(int)
    # Tính Recall
    recall = recall_score(labels, preds)
    # Giữ threshold tốt nhất
    if recall > best_recall:
        best_recall = recall
        best_threshold = t

# Lưu threshold và recall tốt nhất vào file config.json
config = {
    "threshold": float(best_threshold),
    "recall": float(best_recall)
}

with open("artifacts/config.json", "w") as f:
    json.dump(config, f, indent=2)

print("Best threshold:", best_threshold)
