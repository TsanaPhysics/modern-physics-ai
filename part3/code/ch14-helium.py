import torch
from torch import nn
torch.manual_seed(14); torch.set_default_dtype(torch.float64)
EV = 27.2114
net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(),
                    nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

def log_psi(r):                        # r holds both electrons: 6 numbers
    a, b = r[:, :3].norm(dim=1), r[:, 3:].norm(dim=1)
    c = (r[:, :3] - r[:, 3:]).norm(dim=1)
    f = lambda p, q: net(torch.stack((p, q, c), 1))[:, 0]
    return -2*(a + b) + c/(2*(1 + c)) + f(a, b) + f(b, a)

def local_energy(r):
    r = r.detach().requires_grad_()
    g = torch.autograd.grad(log_psi(r).sum(), r, create_graph=True)[0]
    bend = sum(torch.autograd.grad(g[:, i].sum(), r, retain_graph=True)[0][:, i]
               for i in range(6))
    a, b = r[:, :3].norm(dim=1), r[:, 3:].norm(dim=1)
    c = (r[:, :3] - r[:, 3:]).norm(dim=1)
    kinetic = -0.5*(bend + (g**2).sum(1))
    return (kinetic - 2/a - 2/b + 1/c).detach()

@torch.no_grad()
def walk(r, steps):                    # Metropolis: follow psi^2
    for _ in range(steps):
        new = r + 0.35*torch.randn_like(r)
        go = torch.rand(len(r)) < torch.exp(2*(log_psi(new) - log_psi(r)))
        r = torch.where(go[:, None], new, r)
    return r

def measure(r, rounds):
    E = []
    for _ in range(rounds):
        r = walk(r, 10); E.append(local_energy(r))
    E = EV*torch.cat(E)
    return E.mean().item(), E.std().item()

r = walk(torch.randn(1000, 6), 300)
opt = torch.optim.Adam(net.parameters(), lr=0.003)
track = []
print("step   energy (eV)   spread (eV)")
for step in range(2001):
    if step in (0, 100, 500, 2000):
        E, s = measure(walk(r, 100), 100)
        print(f"{step:4d}{E:12.2f}{s:13.2f}")
    r = walk(r, 10)
    e = local_energy(r)
    track.append((EV*e.mean().item(), EV*e.std().item()))
    e = e.clamp(e.median() - 5, e.median() + 5)
    J = 2*((e - e.mean())*log_psi(r)).mean()  # slope of energy
    opt.zero_grad(); J.backward(); opt.step()
print("measured      -79.01")
