import torch
from torch import nn
torch.manual_seed(23)
GAP = 7.60e-5                          # mass-squared gap (eV^2)
misfit = nn.functional.cross_entropy

def survive(deg, sun):                 # chance to stay electron type
    a = torch.deg2rad(deg)[:, None]
    MeV = torch.linspace(2, 8, 12)               # reactor, 52.5 km
    P = 1 - torch.sin(2*a)**2*torch.sin(1267*GAP*52.5/MeV)**2
    if not sun: return P
    MeV = torch.linspace(1, 12, 12)              # from the Sun
    c = torch.cos(2*a) - 1.53e-5*MeV/GAP         # dense core pushes
    c = c/torch.sqrt(c**2 + torch.sin(2*a)**2)
    return torch.cat([P, 0.5 + 0.5*c*torch.cos(2*a)], 1)

def measure(n, sun):                   # any angle, 2% noise
    deg = 90*torch.rand(n); P = survive(deg, sun)
    return deg, 4*(P + 0.02*torch.randn_like(P)) - 2

def train(sun, outs):
    net = nn.Sequential(nn.Linear(24 if sun else 12, 64), nn.Tanh(),
                        nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outs))
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    for step in range(4000):
        deg, x = measure(512, sun); out = net(x)
        if outs == 1: J = ((out[:, 0] - deg/90)**2).mean()
        else: J = misfit(out, deg.long().clamp(max=89))
        opt.zero_grad(); J.backward(); opt.step(); plan.step()
    return net

one, many, both = train(False, 1), train(False, 90), train(True, 90)
torch.manual_seed(5)
x = 4*(survive(torch.tensor([33.6]), True) + 0.02*torch.randn(1, 24)) - 2
with torch.no_grad():                  # first 12 numbers: reactor only
    single = 90*one(x[:, :12])[0, 0]
    chance = [torch.softmax(net(v)[0], 0)
              for net, v in ((many, x[:, :12]), (both, x))]

if __name__ == "__main__":
    print(f"true angle 33.6, one-number answer {single:.1f}\n")
    print("chance that the angle is   below 45   above 45")
    for name, p in zip(("reactor", "reactor + Sun"), chance):
        print(f"{name:26s}{100*p[:45].sum():7.0f}%{100*p[45:].sum():10.0f}%")
