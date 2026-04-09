import torch
import torch.nn as nn

class DQN(nn.Module):
    """
    Deep Q Network for routing next-hop decision
    """
    def __init__(self, state_size=65, action_size=5):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)
