import torch
from torch import nn
torch.manual_seed(17)
GROW, PUSH, DT = 100.0, 500.0, 0.001   # 1/s, cm/s, s

def run(policy, z, steps, grow=GROW, noise=0.05):
    u, cost = torch.zeros_like(z), 0   # z = how far the plasma is off (cm)
    for k in range(steps):
        seen = z + noise*torch.randn_like(z)       # sensor noise
        now = torch.stack([seen/5, u/PUSH], 1)
        want = PUSH*torch.tanh(policy(now)[:, 0])
        u = u + 0.5*(want - u)                     # the coil lags
        z = (z + DT*(grow*z + u)).clamp(-20, 20)   # it runs
        cost = cost + (z**2 + 0.5*(u/PUSH)**2).mean()
    return z, cost/steps

policy = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(policy.parameters(), lr=0.003)
for game in range(1500):
    start = 6*torch.rand(256) - 3                        # up to 3 cm off
    z, J = run(policy, start, 60)
    opt.zero_grad(); J.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()

print("pushed by   lost, same plasma   lost, plasma 40% faster")
with torch.no_grad():
    for push in (1.0, 3.0, 4.0, 4.5, 5.0):
        z0 = torch.full((2000,), push)
        a, b = (run(policy, z0, 200, g)[0].abs() > 1
                for g in (GROW, 1.4*GROW))
        print(f"{push:5.1f} cm{100*a.float().mean():15.0f}%"
              f"{100*b.float().mean():22.0f}%")
