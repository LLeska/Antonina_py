import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class MyDataset(Dataset):
    def __init__(self, n, device, noise=0.05):
        beacons = torch.tensor([[0., 0.], [10., 0.], [10., 10.], [0., 10.]], device=device)
        self.y = torch.rand(n, 2, device=device) * 10
        diff = self.y.unsqueeze(1) - beacons
        self.x = torch.linalg.vector_norm(diff, dim=2)
        self.x += torch.randn_like(self.x) * noise

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print(device)

torch.manual_seed(42)


dataset_train = MyDataset(50000, device)
dataset_val = MyDataset(20000, device)
dataset_test = MyDataset(10000, device)

loader_train = DataLoader(
    dataset_train,
    batch_size=320,
    shuffle=True
)


loader_val = DataLoader(
    dataset_val,
    batch_size=320,
    shuffle=False
)

model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64,64),
    nn.ReLU(),
    nn.Linear(64, 2)
)
model = model.to(device)
try:
    model.load_state_dict(
        torch.load("best_model.pt", weights_only=True,
        map_location=device)
    )
except FileNotFoundError:
    print("FileNotFoundError, model will be filled by random weights")
except RuntimeError as e:
    print(f"Failed to load checkpoint: {e}")
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
best_val_loss = float("inf")
break_counter = 0
for epoch in range(1000):
    train_loss = 0.0
    val_loss = 0.0
    model.train()
    for xb, yb in loader_train:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(dataset_train)
    model.eval()
    with torch.inference_mode():
        for xb, yb in loader_val:
            pred = model(xb)
            loss = criterion(pred, yb)
            val_loss += loss.item() * xb.size(0)
    val_loss /= len(dataset_val)
    if val_loss < best_val_loss:
        torch.save(model.state_dict(), "best_model.pt")
        best_val_loss = val_loss
        break_counter = 0
    else:
        break_counter +=1
        if break_counter == 20:
            break
    if epoch % 1 == 0:
        print(f"epoch {epoch} | train {train_loss} | val {val_loss}")

loader_test = DataLoader(
    dataset_test,
    batch_size=320,
    shuffle=False
)
model.load_state_dict(
    torch.load("best_model.pt", weights_only=True,
        map_location=device)
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
model.eval()
test_loss = 0
with torch.inference_mode():
    for xb, yb in loader_test:
        pred = model(xb)
        loss = criterion(pred, yb)
        test_loss += loss.item() * xb.size(0)
test_loss /= len(dataset_test)
print(test_loss)