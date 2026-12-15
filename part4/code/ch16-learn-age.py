import torch
from torch import nn
torch.manual_seed(16)
LIFE = 5700/0.6931                     # mean life of carbon-14 (years)

def count(n, young=0.0):               # simulated counting experiments
    age = 45000*torch.rand(n)
    left = (1 - young)*torch.exp(-age/LIFE) + young      # stray new carbon
    seen = torch.poisson(20000*left + 200)               # sample + background
    return age, (torch.log(seen) - 8)/2

net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                    nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.Adam(net.parameters(), lr=0.003)
plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)

def answer(x):                         # best age and its +- (years)
    out = net(x[:, None])
    return 45000*out[:, 0], 1000*torch.exp(out[:, 1])

for step in range(6000):
    age, x = count(1024)
    best, pm = answer(x)
    J = (torch.log(pm) + (age - best)**2/(2*pm**2)).mean()
    opt.zero_grad(); J.backward(); opt.step(); plan.step()

print("true age (years)  typical +-  inside  inside if 1% new carbon")
with torch.no_grad():
    clean, dirty = count(200000), count(200000, young=0.01)
    for lo, hi in ((1, 10), (10, 20), (20, 30), (30, 40)):
        row = f"{1000*lo:6d} to {1000*hi:5d}"
        for i, (age, x) in enumerate((clean, dirty)):
            s = (age > 1000*lo) & (age < 1000*hi)
            best, pm = answer(x[s])
            ok = 100*((age[s] - best).abs() < pm).float().mean()
            row += f"{pm.mean():12.0f}{ok:9.0f}%" if i == 0 else f"{ok:13.0f}%"
        print(row)
