import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """
    Exact same LSTM model as used in python/model.py
    """
    def __init__(self, input_size=8, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out
