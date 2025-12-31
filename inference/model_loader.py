import torch
from model import FraudMLP

def load_model(model_path, input_dim, device):
    model = FraudMLP(input_dim).to(device)
    state_dict = torch.load(model_path, weights_only=True, map_location=device)  # map_location=device → chạy được cả CPU/GPU
    model.load_state_dict(state_dict)
    model.eval()
    return model
