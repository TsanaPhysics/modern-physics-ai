import numpy as np, torch
torch.manual_seed(27); torch.set_default_dtype(torch.float64)
read = lambda f: torch.tensor(np.loadtxt(f, delimiter=",", skiprows=1))
z, mu, err = read("supernovae.csv").T
bao = read("bao.csv"); zb, kind, ruler = bao[:, 0], bao[:, 1], bao[:, 2]
C = bao[:, 3:]
grid = torch.linspace(0, 2.6, 600); a = 1/(1 + grid)
step = grid[1] - grid[0]
summed = lambda y: torch.cat([torch.zeros(1),
                              torch.cumsum((y[1:] + y[:-1])/2*step, 0)])

def at(y, x):                          # read a curve between grid points
    i = (x/step).long().clamp(max=598); t = x/step - i
    return y[i]*(1 - t) + y[i + 1]*t

class World(torch.nn.Module):          # flat, with a chosen dark energy
    def __init__(s, freedom):
        super().__init__(); s.freedom = freedom
        s.m, s.r = (torch.nn.Parameter(torch.tensor(v)) for v in (.3, 30.))
        s.q = torch.nn.Parameter(torch.tensor([-1., 0.]))
        s.net = torch.nn.Sequential(torch.nn.Linear(1, 24), torch.nn.Tanh(),
                                    torch.nn.Linear(24, 1))
    def w(s):                          # pressure / density
        if s.freedom == "constant": return -torch.ones_like(a)
        if s.freedom == "line": return s.q[0] + s.q[1]*(1 - a)
        return -1 + s.net(4*a[:, None] - 2.4)[:, 0]
    def curves(s):
        dark = torch.exp(3*summed((1 + s.w())/(1 + grid)))
        E = torch.sqrt(s.m*(1 + grid)**3 + (1 - s.m)*dark)
        return summed(1/E), 1/E
    def misses(s):
        M, D = s.curves(); d = at(M, z)
        g = mu - 5*torch.log10((1 + z)*d)
        dm, dh = at(M, zb), at(D, zb)
        return g, s.r*torch.where(kind == 0, (zb*dm*dm*dh)**(1/3),
                                  torch.where(kind == 1, dm, dh)) - ruler

def fit(freedom, sn, b):               # sn, b : which data it may see
    best = None
    for start in range(3 if freedom == "network" else 1):
        s = World(freedom); w = sn/err**2; P = torch.linalg.inv(C[b][:, b])
        opt = torch.optim.LBFGS(s.parameters(), max_iter=400,
                                line_search_fn="strong_wolfe")
        def total():
            g, e = s.misses(); g0 = (w*g).sum()/w.sum()
            return (w*(g - g0)**2).sum() + e[b] @ P @ e[b], g0
        def close():
            opt.zero_grad(); J = total()[0]; J.backward(); return J
        opt.step(close); J, g0 = total()
        if best is None or J < best[0]: best = (J.item(), s, g0.item())
    return best

one, every = torch.ones(len(z)), torch.arange(len(zb))
kinds = ("constant", "line", "network")

def exam(freedom):                     # hide one part in seven, seven times
    part = torch.randperm(len(z), generator=torch.Generator().manual_seed(7))
    part, where = part % 7, torch.unique(zb, return_inverse=True)[1]
    out = torch.zeros(2)
    for k in range(7):
        _, s, g0 = fit(freedom, (part != k)*one, every[where != k])
        g, e = s.misses(); hid = every[where == k]
        out[0] += ((g - g0)**2/err**2)[part == k].sum().detach()
        out[1] += (e[hid] @ torch.linalg.inv(C[hid][:, hid])
                   @ e[hid]).detach()
    return out

if __name__ == "__main__":
    print("dark energy   free numbers   miss, all seen   "
          "miss, hidden (stars + rulers)")
    for f in kinds:
        J, s, _ = fit(f, one, every); t = exam(f)
        n = {"constant": 0, "line": 2, "network": 73}[f]
        print(f"{f:10s}{n:10d}{J:18.1f}{t.sum():18.1f}"
              f"   ({t[0]:.1f} + {t[1]:.1f})")
        if f == "line": print(f"           today w = {s.q[0]:.2f}, "
                              f"long ago w = {s.q.sum():.2f}")
