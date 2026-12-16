import torch
from torch import nn
torch.manual_seed(21)
MZ, WZ, SIN2 = 91.19, 2.495, 0.231     # Z mass, width (GeV), mixing

def strength(s, c):                    # e- e+ > mu- mu+ by photon + Z
    gv, ga = -0.5 + 2*SIN2, -0.5
    k = s/(4*SIN2*(1 - SIN2))/torch.complex(s - MZ**2, s*0 + MZ*WZ)
    r, z = k.real, k.abs()**2
    return torch.log((1 + 2*r*gv**2 + z*(gv**2 + ga**2)**2)*(1 + c*c)
                     + (4*r*ga**2 + 8*z*gv**2*ga**2)*c)

def boost(p, v):                       # v: velocity of the new frame
    g = 1/torch.sqrt(1 - (v*v).sum(-1, keepdim=True))
    vp = (p[..., 1:]*v).sum(-1, keepdim=True)
    E = p[..., :1]
    return torch.cat([g*(E + vp), p[..., 1:]
                      + v*(g*g/(g + 1)*vp + g*E)], -1)

def unit(n):
    x = torch.randn(n, 3); return x/x.norm(dim=1, keepdim=True)

def events(n, moving=False):
    e = 30 + 30*torch.rand(n, 1)       # beam energy (GeV)
    a, b = torch.tensor([[0., 0., 1.]]).expand(n, 3), unit(n)
    if moving: a = unit(n)
    c = (a*b).sum(1)
    P = torch.stack([torch.cat([e, s*e*d], 1)
                     for d in (a, b) for s in (1, -1)], 1)
    if moving: P = boost(P, 0.6*torch.rand(n, 1, 1)*unit(n)[:, None])
    return P, strength(4*e[:, 0]**2, c)

dot = lambda p, q: p[:, 0]*q[:, 0] - (p[:, 1:]*q[:, 1:]).sum(1)
def numbers(P):  return P.flatten(1)/50     # 16 numbers
def products(P):                         # 2 invariants
    s, t = 2*dot(P[:, 0], P[:, 1]), -2*dot(P[:, 0], P[:, 2])
    return torch.stack([s.sqrt()/30 - 3, 1 + 2*t/s], 1)

def train(view, n):
    P, y = events(n); x = view(P)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.Tanh(),
                        nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
    for step in range(3000):
        i = torch.randint(n, (min(n, 256),))
        J = ((net(x[i])[:, 0] - y[i])**2).mean()
        opt.zero_grad(); J.backward(); opt.step(); plan.step()
    return net

def miss(net, view, moving):
    P, y = events(20000, moving)
    with torch.no_grad(): e = net(view(P))[:, 0] - y
    return 100*(torch.exp(e.abs().median()) - 1)

print("training   raw momenta           invariants")
print("events     lab     moving        lab     moving")
for n in (100, 1000, 10000):
    line = f"{n:6d}"
    for view in (numbers, products):
        net = train(view, n)
        line += "".join(f"{miss(net, view, m):8.1f}%" for m in (0, 1)) + "    "
    print(line)
