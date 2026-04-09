import pandas as pd
import torch

def load_rl_dataset(path="network_dataset_rl.csv"):
    """
    Load RL-ready dataset
    Returns PyTorch tensor
    """
    df = pd.read_csv(path)
    features = df[["queue_length", "packet_rate", "delay"]].values
    return torch.tensor(features, dtype=torch.float32)
