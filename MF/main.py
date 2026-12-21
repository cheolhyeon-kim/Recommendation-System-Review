import torch
from torch.utils.data import DataLoader
from Models.MF import MF
from Utils.data_utils import load_data, set_seed
from Utils.dataset import RatingDataset
from Utils.evaluation import rmse

data_path = "Data/ml-100k/u.data"
dim = 20
lamb = 0.05
lr = 0.01
batch_size = 256
epochs = 30

set_seed(0)


user_count, item_count, train, valid, test = load_data(data_path)
train_set, valid_set, test_set = RatingDataset(train), RatingDataset(valid), RatingDataset(test)
loader = DataLoader(train_set, batch_size = batch_size, shuffle = True)

model = MF(user_count, item_count, dim, lamb)
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

for epoch in range(1, epochs+1):
    for user, item, rating in loader:
        loss = model.get_loss(user, item, rating)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch}   train RMSE {rmse(model, train_set):.4f}  valid RMSE {rmse(model, valid_set):.4f}")


print(f"valid RMSE {rmse(model, valid_set):.4f}")

with torch.no_grad():
    R_hat = model.user_emb.weight @ model.item_emb.weight.T  

print(R_hat.shape)
print(R_hat[:5, :10].round(decimals=2))   