import torch
import torch.nn as nn

class StateEncoder(nn.Module):
    """
    LSTM State Encoder for RL
    Encodes network history into compact state
    """
    def __init__(self, input_size=3, hidden_size=64):
        super(StateEncoder, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return hidden[-1]
