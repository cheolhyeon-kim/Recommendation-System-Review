import random
import numpy as np
import pandas as pd
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_data(path):
    df = pd.read_csv(path, sep="\t", names=["user","item","rating","time"])

    #임베딩 행번호 교체
    df["user"] = df["user"].astype("category").cat.codes
    df["item"] = df["item"].astype("category").cat.codes
    user_count = df["user"].max() +1
    item_count = df["item"].max() +1

    df= df.sample(frac=1).reset_index(drop=True)
    n = len(df) // 10
    test = df[:n]
    valid = df[n:2*n]
    train = df[2*n:]

    return user_count, item_count, train, valid, test

