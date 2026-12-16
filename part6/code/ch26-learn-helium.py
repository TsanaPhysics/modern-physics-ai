import numpy as np, torch
torch.manual_seed(26); rng = np.random.default_rng(26)
ME, Q, B = 0.511, 1.2933, 2.2246       # electron, n-p gap, deuteron (MeV)
add = np.trapezoid
T = np.geomspace(10, 0.03, 500)        # temperature of the light (MeV)

def plasma():                          # light + electrons: density, ratio
    p = np.linspace(1e-3, 35, 800)[:, None]
    e = np.hypot(p, ME/T); f = 2/np.pi**2/(np.exp(e) + 1)
    rho, push = add(p*p*e*f, p, axis=0), add(p**4/e*f, p, axis=0)/3
    s = rho + push + 4*np.pi**2/45     # entropy fixes the neutrinos' T
    return rho + np.pi**2/15, (s/(11*np.pi**2/45))**(1/3)
RHO, RATIO = plasma(); TN = T*RATIO    # TN: temperature of neutrinos

def rates():                           # n -> p and p -> n, times lifetime
    p = np.geomspace(1e-3, 400, 3000)[:, None]*ME
    e = np.hypot(p, ME); up, down = 0, 0
    F = lambda x: 1/(np.exp(np.clip(x, -700, 700)) + 1)
    for s in (1, -1):                  # electron made, positron absorbed
        nu = Q - s*e                   # > 0 neutrino made, < 0 absorbed
        w = p*p*nu**2/ME**5/1.6361
        up = up + add(w*F(-s*e/T)*F(-nu/TN), p, axis=0)
        down = down + add(w*F(s*e/T)*F(nu/TN), p, axis=0)
    return up, down
UP, DOWN = rates()

def helium(kinds, eta=6.1, life=878.4):    # the slow program
    rho = T**4*RHO + kinds*7*np.pi**2/120*TN**4
    H = np.sqrt(8*np.pi/3*rho)/1.22089e22/6.5821e-22    # per second
    dt = -np.diff(np.log(TN))/np.sqrt(H[1:]*H[:-1])
    a, b = (np.sqrt(r[1:]*r[:-1])/life for r in (UP, DOWN))
    x = [1/(1 + np.exp(Q/T[0]))]       # share of neutrons
    for d, u, w in zip(dt, a, b):
        x.append(w/(u+w) + (x[-1] - w/(u+w))*np.exp(-(u+w)*d))
    deut = 1.4e-10*6.5*eta*(T/938.9)**1.5*np.exp(B/T)
    start = np.interp(np.log(GATE), np.log(deut), np.arange(len(T)))
    return 2*np.interp(start, np.arange(len(T)), x)
GATE = 0.036                           # set once: Y = 0.247 for 3 kinds

lo, hi = torch.tensor([1., 3.]), torch.tensor([5., 10.])   # kinds, eta
net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                          torch.nn.Linear(32, 32), torch.nn.Tanh(),
                          torch.nn.Linear(32, 1))
def copy(q):                           # the fast copy of the program
    return 0.24 + 0.05*net(2*(q - lo)/(hi - lo) - 1)[:, 0]

def run(q):                            # ask the slow program
    ans = [helium(*r) for r in q.double().tolist()]
    return torch.tensor(ans).float()

ask = lo + (hi - lo)*torch.rand(60, 2); ans = run(ask)
opt = torch.optim.LBFGS(net.parameters(), max_iter=800, history_size=50,
                        tolerance_grad=1e-10, tolerance_change=1e-12,
                        line_search_fn="strong_wolfe")
def step():
    opt.zero_grad(); J = 1e6*((copy(ask) - ans)**2).mean(); J.backward()
    return J
opt.step(step)

if __name__ == "__main__":
    new = lo + (hi - lo)*torch.rand(200, 2)
    with torch.no_grad():
        worst = abs(copy(new) - run(new)).max()
        print(f"60 runs to learn, worst error on 200 new ones {worst:.5f}")
        for k in (2., 3., 4., 10.):
            q = torch.tensor([[k, 6.1]])
            print(f"kinds {k:4.0f}   program {run(q)[0]:.4f}"
                  f"   copy {copy(q)[0]:.4f}")
        # a million guesses, kept in proportion to how well they fit
        q = torch.stack([1 + 4*torch.rand(10**6),
                         6.12 + 0.04*torch.randn(10**6)], 1)
        w = torch.exp(-((copy(q) - 0.2458)/0.0013)**2/2)
        m = (w*q[:, 0]).sum()/w.sum()
        s = ((w*(q[:, 0] - m)**2).sum()/w.sum())**.5
        print(f"helium 0.2458 +- 0.0013 says kinds = {m:.2f} +- {s:.2f}")
