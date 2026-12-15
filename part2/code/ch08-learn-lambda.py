import torch
torch.manual_seed(8)
d, L = 0.500, 1.00                     # slit spacing (micrometre), screen distance (m)
lam_true = 5.36                        # pm, electrons at 50 kV
grid = torch.linspace(-40, 40, 4001)   # screen, micrometre

def density(x, lam):                   # probability per micrometre
    shape = lambda x: 1 + torch.cos(2*torch.pi*x*d/(lam*L))
    return shape(x) / (shape(grid).mean()*80)

p = density(grid, torch.tensor(lam_true))
dots = grid[torch.multinomial(p, 200, replacement=True)]

def loss(lam):                         # average surprise
    return -torch.log(density(dots, lam) + 1e-3).mean()

print("start   end (pm)   J")
for start in (3.0, 4.5, 5.0, 6.0, 8.0):
    lam = torch.tensor(start, requires_grad=True)
    opt = torch.optim.Adam([lam], lr=0.01)
    for step in range(1500):
        J = loss(lam)
        opt.zero_grad(); J.backward(); opt.step()
    print(f"{start:4.1f}{lam.item():10.3f}{J.item():9.3f}")
