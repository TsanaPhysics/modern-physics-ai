import torch
from torch import nn
from screen import make
torch.manual_seed(9)
x_train, y_train = make(400, electrons=100)
x_test, y_test = make(4000, electrons=100)

dense = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
conv = nn.Sequential(
    nn.Unflatten(1, (1, 64)),
    nn.Conv1d(1, 16, kernel_size=13), nn.ReLU(), # 16 patterns
    nn.AdaptiveAvgPool1d(1), nn.Flatten(),       # whole screen
    nn.Linear(16, 2))

print("network  weights   train    test")
for name, net in (("dense", dense), ("conv", conv)):
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for step in range(1500):
        J = nn.functional.cross_entropy(net(x_train), y_train)
        opt.zero_grad(); J.backward(); opt.step()
    right = lambda x, y: 100*(net(x).argmax(1) == y).float().mean().item()
    size = sum(p.numel() for p in net.parameters())
    print(f"{name:7s}{size:8d}{right(x_train, y_train):8.1f}%{right(x_test, y_test):7.1f}%")
