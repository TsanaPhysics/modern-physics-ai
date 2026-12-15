# a deep network sorts particles from raw p and speed
import numpy as np, torch
from torch import nn
from particles import make
torch.manual_seed(0)

def load(n, seed):
    p, beta, kind = make(n, seed)
    x = torch.tensor(np.stack([p, beta], 1), dtype=torch.float32)
    return x, torch.tensor(kind)

x, kind = load(3000, seed=4)
mean, sd = x.mean(0), x.std(0)

net = nn.Sequential(
    nn.Linear(2, 16), nn.Tanh(),
    nn.Linear(16, 16), nn.Tanh(),
    nn.Linear(16, 3))
loss = nn.CrossEntropyLoss()
opt = torch.optim.Adam(net.parameters(), lr=0.01)

for step in range(2001):
    J = loss(net((x - mean) / sd), kind)
    opt.zero_grad()
    J.backward()           # backpropagation
    opt.step()
    if step % 500 == 0:
        print(f"step {step:4d}   J = {J.item():.4f}")

x, kind = load(3000, seed=5)
guess = net((x - mean) / sd).argmax(1)
print(f"new particles: {100 * (guess == kind).float().mean():.1f}% correct")
print("rows = true, columns = guess (pion, kaon, proton)")
for k in range(3):
    print([int(((kind == k) & (guess == j)).sum()) for j in range(3)])
