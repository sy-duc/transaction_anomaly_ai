import torch.nn as nn

class FraudMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),  # 30% neuron bị tắt Mỗi batch → không dựa dẫm vào một vài neuron mạnh

            # Layer 2
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Output Layer
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)
