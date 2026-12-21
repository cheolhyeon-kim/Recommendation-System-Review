import torch
from torch.utils.data import Dataset

class RatingDataset(Dataset):
    def __init__(self, df):
        self.user = torch.tensor(df["user"].values, dtype=torch.long)
        self.item = torch.tensor(df["item"].values, dtype=torch.long)
        self.rating = torch.tensor(df["rating"].values, dtype=torch.long)
    def __len__(self):
        return len(self.rating)
    
    def __getitem__(self, idx):
        return self.user[idx], self.item[idx], self.rating[idx]