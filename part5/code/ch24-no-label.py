import numpy as np, torch
from torch import nn
D = np.loadtxt("cms-dimuon.csv.gz", delimiter=",").T
pt, eta, phi, M = D[[0, 3]], D[[1, 4]], D[[2, 5]], D[6]
n = np.arange(len(M)); hi, lo = (pt.argmax(0), n), (pt.argmin(0), n)
safe = np.stack([np.log(pt[hi]/M), np.log(pt[lo]/M),
                 eta[hi], eta[lo]], 1)           # mass removed
leaky = np.stack([np.log(pt[hi]), np.log(pt[lo]), eta[hi] - eta[lo],
                  np.cos(phi[0] - phi[1])], 1)   # mass hides here

def choose(view, low, high, keep=0.2):
    near = abs(np.log(M/np.sqrt(low*high))) < 0.28
    m, x = M[near], torch.tensor(view[near]).float()
    x = (x - x.mean(0))/x.std(0)
    inside = (m > low) & (m < high)              # the only "label"
    edge = (m > 0.95*low) & (m < 1.12*high) & ~inside
    y, part = torch.tensor(inside).float(), np.arange(len(m)) % 5
    good = np.zeros(len(m), bool)
    for k in range(5):                 # judge events never trained on
        torch.manual_seed(k)
        t = torch.tensor(np.flatnonzero((part != k) & ~edge))
        net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(),
                            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), 0.003, weight_decay=1e-3)
        for step in range(600):
            i = t[torch.randint(len(t), (512,))]
            J = nn.functional.binary_cross_entropy_with_logits(
                net(x[i])[:, 0], y[i],
                pos_weight=(1 - y[t]).sum()/y[t].sum())
            opt.zero_grad(); J.backward(); opt.step()
        with torch.no_grad(): p = net(x)[:, 0].numpy()
        mine = part == k
        good[mine] = p[mine] > np.quantile(p[mine], 1 - keep)
    return m, inside, edge, good

def bump(m, inside, edge, low, high):  # seen, expected, sigma
    b = np.linspace(m.min(), m.max(), 41); mid = (b[1:] + b[:-1])/2
    n, hit = np.histogram(m, b)[0], np.histogram(m[edge | inside], b)[0]
    f = hit == 0                       # neighbours fix the background
    c = np.polyfit(mid[f] - low, np.log(np.maximum(n[f], .5)), 2,
                   w=np.sqrt(np.maximum(n[f], 1)))
    g = np.linspace(0, high - low, 100)
    e = np.exp(np.polyval(c, g)).mean()*(high - low)/(b[1] - b[0])
    s = inside.sum()
    return s, e, np.sign(s - e)*np.sqrt(2*(s*np.log(s/e) - s + e))

if __name__ == "__main__":
    print("window (GeV)   inputs    seen  expected   sigma")
    for low, high in ((9.3, 9.65), (13.5, 14.5)):
        for name, view in (("all pairs", None), ("safe", safe),
                           ("leaky", leaky)):
            m, inside, edge, good = choose(safe if view is None else view,
                                           low, high)
            if view is None: good[:] = True
            s, e, z = bump(m[good], inside[good], edge[good], low, high)
            print(f"{low:4.1f}-{high:5.2f}     {name:9s}{s:5d}{e:9.0f}{z:9.1f}")
