import torch
from torch.utils.data import DataLoader
from dataset import dataset
from main import model

epochs = 5
if epochs <= 0:
    raise ValueError("Epochs must be positive")
loader = DataLoader(dataset, batch_size=32, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()
for epoch in range(epochs):
    for x, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
