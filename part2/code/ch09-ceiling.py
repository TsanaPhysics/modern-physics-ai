import torch
from torch import nn
from screen import make, pattern, BINS
torch.manual_seed(9)

def network():
    return nn.Sequential(nn.Unflatten(1, (1, BINS)),
        nn.Conv1d(1, 32, kernel_size=25), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 2))

s, f = torch.meshgrid(torch.linspace(6, 12, 49), torch.arange(24)/24, indexing="ij")
log_p = torch.log(pattern(s.flatten(), (s*f).flatten()) + 1e-12)

def ceiling(x):                        # best possible: average over every fringe pattern
    score = torch.logsumexp(x @ log_p.T, 1) - torch.log(torch.tensor(float(len(log_p))))
    return score > x.sum(1) * torch.log(torch.tensor(1/BINS))

nets = {}
print("electrons  network  ceiling")
for n in (10, 20, 50, 100, 200):
    net = nets[n] = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    for step in range(4000):
        x, y = make(256, n)            # fresh screens every step
        J = nn.functional.cross_entropy(net(x*20/n), y)
        opt.zero_grad(); J.backward(); opt.step()
    x, y = make(10000, n)
    a = (net(x*20/n).argmax(1) == y).float().mean()
    b = (ceiling(x) == y).float().mean()
    print(f"{n:7d}{100*a:10.1f}%{100*b:8.1f}%")

print("\n100 electrons   said wave   average sureness")
for name, lo, hi in (("as trained", 6, 12), ("narrower", 3, 4)):
    x, y = make(10000, 100, lo, hi)
    P = nets[100](x*0.2).softmax(1).detach()[y == 1]
    print(f"{name:12s}{100*(P[:,1] > 0.5).float().mean():12.1f}%{100*P.max(1).values.mean():14.1f}%")
