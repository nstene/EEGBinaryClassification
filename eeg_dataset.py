import torch
from torch.utils.data import Dataset

class EEGDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.data_list[idx]

        # Features
        x = sample["features"]  # shape (8chans * 6feats,)
        x = torch.tensor(x, dtype=torch.float32)

        # Label
        y = sample["state"]
        y = torch.tensor(y, dtype=torch.float32)

        return x, y