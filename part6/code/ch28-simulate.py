import numpy as np, torch
torch.manual_seed(28); rng = np.random.default_rng(28)
z, mu, err = np.loadtxt("supernovae.csv", delimiter=",", skiprows=1).T
bins = np.array_split(np.arange(len(z)), 20)    # 79 stars in each

u = np.linspace(0, 1, 60)[:, None]
grid = np.linspace(0, 1, 201)          # every amount of matter, 0 to 1
curve = np.array([5*np.log10((1+z)*z*np.trapezoid(
    1/np.sqrt(m*(1 + u*z)**3 + 1 - m), u, axis=0)) for m in grid])

def squeeze(y):                        # 1580 stars -> 20 numbers
    w = 1/err**2
    b = np.stack([(y*w)[..., i].sum(-1)/w[i].sum() for i in bins], -1)
    return (b - b.mean(-1, keepdims=True))*10
base = curve[60]                       # plot misses around this world

def universes(n, trick=lambda n: 0):   # n skies, known matter
    k = rng.integers(0, 201, n); noise = rng.standard_normal((n, len(z)))
    x = squeeze(curve[k] - base + err*noise + trick(n))
    return torch.tensor(x).float(), torch.tensor(grid[k]).float()

def train(trick=lambda n: 0, n=60000):
    x = [universes(2000, trick) for _ in range(n//2000)]
    x, m = (torch.cat(t) for t in zip(*x))
    net = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
    for _ in range(3000):
        i = torch.randint(0, n, (512,)); a, s = net(x[i]).T
        J = (s + ((m[i] - a)/s.exp())**2/2).mean()
        opt.zero_grad(); J.backward(); opt.step(); rate.step()
    return net

def answer(net, x):                    # matter, and how sure
    with torch.no_grad(): a, s = net(x).T
    return a, s.exp()
sky = torch.tensor(squeeze((mu - base)[None])).float()

if __name__ == "__main__":
    net = train(); x, m = universes(4000); a, s = answer(net, x)
    for k in (1, 2):
        print(f"truth inside {k} error bar{'s'*(k > 1)}: "
              f"{100*(abs(a - m) < k*s).float().mean():.0f}%")
    a, s = answer(net, sky)
    print(f"real sky: matter {a[0]:.3f} +- {s[0]:.3f}")
