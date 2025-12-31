import torch
import joblib
import json
from inference.model_loader import load_model
from inference.preprocess import preprocess

DEVICE = "cpu"

class FraudInference:
    def __init__(self):
        self.scaler = joblib.load("artifacts/scaler.pkl")
        
        with open("artifacts/config.json") as f:
            self.threshold = json.load(f)["threshold"]

        self.model = load_model(
            "artifacts/model.pth",
            input_dim=29,
            device=DEVICE
        )

    def predict(self, features: dict):
        x_scaled = preprocess(features, self.scaler)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            prob = torch.sigmoid(self.model(x_tensor)).item()

        is_fraud = prob >= self.threshold

        return {
            "probability": prob,
            "is_fraud": is_fraud
        }
