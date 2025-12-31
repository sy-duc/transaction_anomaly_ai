import torch
import joblib
from torch.utils.data import DataLoader
from torch import nn, optim

from model import FraudMLP
from constants import INPUT_DIM, BATCH_SIZE, LR, EPOCHS, DEVICE
from dataset import FraudDataset


# Load scaler
scaler = joblib.load("artifacts/scaler.pkl")

# Tạo Dataset
train_ds = FraudDataset("data/train.csv", scaler)

# Tạo DataLoader
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

# Khởi tạo model, loss function và optimizer
model = FraudMLP(INPUT_DIM).to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Huấn luyện mô hình
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE).view(-1, 1)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}, loss={avg_loss:.4f}")

torch.save(model.state_dict(), "artifacts/model.pth")
