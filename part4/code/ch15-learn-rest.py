import numpy as np, torch
from torch import nn
torch.manual_seed(15)
Z, N, perA, new = np.loadtxt("nuclei.csv", delimiter=",").T
A = Z + N
big = A >= 16
Z, N, A, B, new = Z[big], N[big], A[big], (perA*A)[big], new[big] == 1
even = (Z % 2 == 0)*1.0 + (N % 2 == 0)*1.0 - 1
terms = np.stack([A, -A**(2/3), -Z*(Z - 1)/A**(1/3),
                  -(A - 2*Z)**2/A, even/A**0.5], axis=1)

rng = np.random.default_rng(15)
hide = (rng.random(len(Z)) < 0.2) & ~new           # hidden at random
heavy = (Z >= 90) & ~new                           # a whole region hidden
train = ~hide & ~heavy & ~new

def learn(y, seeds=5):                 # average of a few networks
    X = np.stack([Z/50 - 1, N/75 - 1, Z % 2 - .5, N % 2 - .5], 1)
    X = torch.tensor(X, dtype=torch.float32)
    size, mid = y[train].std(), y[train].mean()
    t = torch.tensor((y - mid)/size, dtype=torch.float32)[:, None]
    out = 0
    for s in range(seeds):
        torch.manual_seed(s)
        net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64),
                            nn.Tanh(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.005)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
        for step in range(6000):
            J = ((net(X[train]) - t[train])**2).mean()
            opt.zero_grad(); J.backward(); opt.step(); plan.step()
        out = out + net(X).detach().numpy()[:, 0]/seeds
    return out*size + mid

coef = np.linalg.lstsq(terms[train], B[train], rcond=None)[0]
drop = terms @ coef
guesses = {"formula": drop, "network": learn(B),
           "both": drop + learn(B - drop)}
groups = {"trained on": train, "hidden at random": hide & ~heavy,
          "first measured after 2016": new & (Z < 90), "heavy, Z >= 90": heavy}
print("typical miss (MeV)       count  formula  network     both")
for name, g in groups.items():
    row = [np.sqrt(((B - v)[g]**2).mean()) for v in guesses.values()]
    print(f"{name:25s}{g.sum():5d}" + "".join(f"{r:9.2f}" for r in row))
