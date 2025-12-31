import pandas as pd
import torch
from torch.utils.data import Dataset


class FraudDataset(Dataset):
    """
    Dataset for credit card fraud detection.
    """
    def __init__(self, csv_path, scaler=None):
        df = pd.read_csv(csv_path)
        
        # Bỏ cột "Class" và "Time" do không cần thiết cho việc huấn luyện
        X_df = df.drop(columns=["Class", "Time"])
        # Lấy cột "Class" làm nhãn
        y = df["Class"].values
        
        # Chuẩn hóa dữ liệu nếu scaler được cung cấp
        if scaler is not None:
            X = scaler.transform(X_df)  # Áp dụng chuẩn hóa (mean, std) đã học
        else:
            X = X_df.values

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
