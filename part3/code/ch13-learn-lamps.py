import torch
from torch import nn
torch.manual_seed(13)
lines = {                              # strong visible lines (nm)
 "H":  [656.3, 486.1, 434.0, 410.2],
 "He": [706.5, 667.8, 587.6, 501.6, 492.2, 471.3, 447.1],
 "Ne": [703.2, 692.9, 650.7, 640.2, 633.4, 614.3, 603.0, 585.2],
 "Na": [589.0, 589.6],
 "Hg": [579.1, 577.0, 546.1, 435.8, 404.7]}
grid = torch.arange(400.0, 720.0, 2.5)

def make(n, blur=2.0):                 # lamps holding any mix of elements
    has = (torch.rand(n, 5) < 0.4).float()
    x = torch.zeros(n, len(grid))
    for j, places in enumerate(lines.values()):
        for p in places:               # strength of every line varies
            shape = torch.exp(-(grid - p)**2 / (2*blur**2))
            x += (has[:, j]*(0.1 + 0.9*torch.rand(n)))[:, None]*shape
    return x + 0.1*torch.randn_like(x), has

net = nn.Sequential(nn.Linear(len(grid), 64), nn.ReLU(), nn.Linear(64, 5))
opt = torch.optim.Adam(net.parameters(), lr=0.002)
for step in range(3000):
    x, has = make(256)
    J = nn.functional.binary_cross_entropy_with_logits(net(x), has)
    opt.zero_grad(); J.backward(); opt.step()

x, has = make(20000)
P = torch.sigmoid(net(x)).detach()
print("say yes if P >     0.1    0.5    0.9")
for j, name in enumerate(lines):
    for word in ("missed", "false alarm"):
        out = f"{name:3s}{word:12s}"
        for cut in (0.1, 0.5, 0.9):
            yes = P[:, j] > cut
            bad = ~yes[has[:, j] == 1] if word == "missed" else yes[has[:, j] == 0]
            out += f"{100*bad.float().mean():6.1f}%"
        print(out)
no_na, he = has[:, 3] == 0, has[:, 1] == 1
wrong = (P[:, 3] > 0.5).float()
print(f"Na false alarm with He {100*wrong[no_na & he].mean():.1f}%,"
      f" without He {100*wrong[no_na & ~he].mean():.1f}%")
