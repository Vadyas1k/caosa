import torch
from torch.utils.data import TensorDataset

X = torch.randn(1000, 10)
y = X.sum(dim=1, keepdim=True)

dataset = TensorDataset(X, y)
