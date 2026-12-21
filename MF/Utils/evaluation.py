import torch

@torch.no_grad()
def rmse(model, dataset):
    pred = model(dataset.user, dataset.item).clamp(1,5) #평점범위로 자르기
    return ((dataset.rating -pred)**2).mean().sqrt().item()