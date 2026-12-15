# can a network guess gamma where it has never been?
import torch
from torch import nn
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

gamma = lambda b: 1 / torch.sqrt(1 - b**2)
net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(),
                    nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.003)
b = torch.linspace(0, 0.9, 200).reshape(-1, 1)     # training range

for step in range(5000):
    J = ((net(b) - gamma(b))**2).mean()
    opt.zero_grad(); J.backward(); opt.step()

print("  v/c   true  network")
for s in (0.30, 0.60, 0.85, 0.95, 0.99, 0.999):
    t = torch.tensor([[s]])
    print(f"{s:.3f} {gamma(t).item():6.2f} {net(t).item():8.2f}")
