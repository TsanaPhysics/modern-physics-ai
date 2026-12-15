import torch
C = 0.0381                             # hbar^2 / 2m in eV nm^2
x = torch.linspace(-0.995, 0.995, 200); dx = x[1] - x[0]
U = torch.where(x.abs() < 0.25, 0.0, 25.0)

def energy(f):                   # average energy of the shape f
    slope = (f[1:] - f[:-1]) / dx
    return (C*slope.pow(2).sum() + (U*f**2).sum()) / (f**2).sum()

torch.manual_seed(11)
found = []
for n in (1, 2, 3):
    f = torch.randn(200, requires_grad=True)  # pure noise
    opt = torch.optim.Adam([f], lr=0.01)
    for step in range(20001):
        g = f
        for old in found:            # remove states already found
            g = g - (g @ old)*old
        E = energy(g)
        if n == 1 and step in (0, 100, 1000, 5000):
            print(f"step {step:5d}   E = {E.item():8.2f} eV")
        opt.zero_grad(); E.backward(); opt.step()
    found.append((g / g.norm()).detach())
    print(f"state {n}      E = {E.item():8.2f} eV")
