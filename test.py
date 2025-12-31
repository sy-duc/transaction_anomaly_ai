import json
import torch
import joblib
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, roc_auc_score

from model import FraudMLP
from constants import INPUT_DIM, BATCH_SIZE, DEVICE
from dataset import FraudDataset


# Load scaler
scaler = joblib.load("artifacts/scaler.pkl")

# Tạo Dataset
test_ds = FraudDataset("data/test.csv", scaler)

# Tạo DataLoader
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# Khởi tạo model
model = FraudMLP(INPUT_DIM).to(DEVICE)
state_dict = torch.load("artifacts/model.pth", weights_only=True)
model.load_state_dict(state_dict)

# Chuyển đổi model sang chế độ đánh giá
model.eval()

# Tìm ngưỡng tối ưu học từ validation
with open("artifacts/config.json") as f:
    threshold = json.load(f)["threshold"]

all_probs, all_labels = [], []

with torch.no_grad():
    for X, y in test_loader:
        X, y = X.to(DEVICE), y.to(DEVICE).view(-1, 1)
        probs = torch.sigmoid(model(X))
        all_probs.append(probs.numpy())
        all_labels.append(y.numpy())

probs = np.vstack(all_probs).ravel()
labels = np.vstack(all_labels).ravel()

# Dự đoán nhãn
preds = (probs >= threshold).astype(int)

print(classification_report(labels, preds))
print("AUC:", roc_auc_score(labels, probs))
