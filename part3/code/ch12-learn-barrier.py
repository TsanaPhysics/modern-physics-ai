import torch
torch.set_default_dtype(torch.float64)
K = 5.123                              # sqrt(2m)/hbar in 1/(nm sqrt(eV))

def through(E, height, width):         # chance of tunnelling, E < height
    k = K*torch.sqrt((height - E).clamp(min=1e-6))
    s = torch.sinh(k*width)
    return 1 / (1 + height**2*s**2 / (4*E*(height - E).clamp(min=1e-6)))

def learn(E, seed):
    torch.manual_seed(seed)
    noise = 1 + 0.05*torch.randn(len(E))
    data = torch.log(through(E, torch.tensor(5.0), torch.tensor(0.50))*noise)
    ends = []
    for start in ((4.5, 0.3), (7.0, 0.3), (9.0, 0.6)):
        w = torch.tensor(start, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=500,
            tolerance_change=0, line_search_fn="strong_wolfe")
        def loss():                    # distance from data
            opt.zero_grad()
            miss = torch.log(through(E, w[0], w[1])) - data
            J = (miss**2).mean(); J.backward(); return J
        opt.step(loss)                 # slope and curvature of J
        ends.append((w[0].item(), abs(w[1].item()), loss().item()))
    return min(ends, key=lambda r: r[2])

print("energies       height (eV)     width (nm)")
for name, lo, hi in (("0.9 to 1.1 eV", 0.9, 1.1), ("0.5 to 4.0 eV", 0.5, 4.0)):
    r = torch.tensor([learn(torch.linspace(lo, hi, 12), s) for s in range(20)])
    m, sd = r.mean(0), r.std(0)
    print(f"{name}{m[0]:9.2f} +- {sd[0]:.2f}{m[1]:9.3f} +- {sd[1]:.3f}")
