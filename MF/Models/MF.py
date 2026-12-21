import torch
import torch.nn as nn


class MF(nn.Module):
    def __init__(self, user_count, item_count, dim, lamb):
        super().__init__()
        self.user_emb = nn.Embedding(user_count, dim) #사용자 벡터 행렬 생성
        self.item_emb = nn.Embedding(item_count, dim) #아이템 벡터

        nn.init.normal_(self.user_emb.weight, std=0.1) # weight은 생성된 임베딩표 자체 이걸 가우시안분포로 초기화 어차피 랜덤임
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.lamb = lamb

    def forward(self, u, i):
        #예측식
        return(self.user_emb(u) * self.item_emb(i)).sum(dim=1) # 원소곱해서 열방향으로 더해서 결과 내기 

    def get_loss(self, u, i, rating):
        # loss function
        err = rating - self(u, i)
        reg = (self.user_emb(u)** 2).sum(dim=1) + (self.item_emb(i)**2).sum(dim=1)
        return (err**2 +self.lamb * reg).sum()