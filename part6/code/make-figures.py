# writes the data files behind the figures (latex/figures/*.dat)
import contextlib, io, os, runpy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
out = os.path.join(here, "..", "latex", "figures"); os.makedirs(out, exist_ok=True)

def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(name)

def save(name, head, *cols):
    np.savetxt(os.path.join(out, name), np.column_stack(cols), fmt="%.5g", header=head, comments="")

def binned(z, y, err, n):              # weighted mean of neighbours in z
    i = np.array_split(np.arange(len(z)), n); w = 1/err**2
    f = lambda q: np.array([(w[j]*q[j]).sum()/w[j].sum() for j in i])
    return f(z), f(y), np.array([w[j].sum()**-.5 for j in i])

# chapter 25 : Hubble's nebulae ; formulas against supernovae ; cover
g = run("ch25-hubble.py"); z, mu, err = g["z"], g["mu"], g["err"]
save("hubble.dat", "d v", g["far"], g["speed"])
save("cover.dat", "z mu", z, mu)
g = run("ch25-learn-formula.py"); w = 1/err**2; see = z < .8; x = np.geomspace(.011, 2.3, 120)
base = 5*np.log10(z*(2 + z)); g0 = (w*(mu - base))[see].sum()/w[see].sum()
b = binned(z, mu - base - g0, err, 26); save("formula.dat", "z y e", *b)
cols = []
for f in (lambda z: z, lambda z: np.exp(z) - 1, lambda z: z*(2 + z), lambda z: z*np.log(2 + z)):
    k = (w*(mu - 5*np.log10(f(z))))[see].sum()/w[see].sum()
    cols.append(5*np.log10(f(x)) + k - 5*np.log10(x*(2 + x)) - g0)
save("formula-lines.dat", "z a b c d", x, *cols)

# chapter 26 : blackbody ; neutrons against time ; ripples ; program and copy
g = run("ch26-firas.py"); nu = np.linspace(.6, 22, 200)
save("firas.dat", "n b", g["line"], g["seen"]); save("glow.dat", "n a c", nu, g["glow"](2.725, nu), g["glow"](3.0, nu))
t = np.loadtxt("planck.csv", delimiter=",", skiprows=1); save("planck.dat", "l d e f", t)
g = run("ch26-learn-helium.py"); T, TN = g["T"], g["TN"]
H = np.sqrt(8*np.pi/3*(T**4*g["RHO"] + 3*7*np.pi**2/120*TN**4))/1.22089e22/6.5821e-22
dt = -np.diff(np.log(TN))/np.sqrt(H[1:]*H[:-1]); sec = np.append(.5/H[0], .5/H[0] + np.cumsum(dt))
a, b = (np.sqrt(r[1:]*r[:-1])/878.4 for r in (g["UP"], g["DOWN"])); X = [1/(1 + np.exp(g["Q"]/T[0]))]
for d, u, v in zip(dt, a, b): X.append(v/(u + v) + (X[-1] - v/(u + v))*np.exp(-(u + v)*d))
save("neutron.dat", "t T x eq", sec, T, X, 1/(1 + np.exp(g["Q"]/TN)))
k = np.linspace(.5, 14, 80); q = torch.tensor(np.column_stack([k, 0*k + 6.1])).float()
save("helium.dat", "k p c", k, [g["helium"](v, 6.1) for v in k], g["copy"](q).detach().numpy())

# chapter 27 : supernovae against an empty world ; size against time ; freedom of w
g = run("ch27-worlds.py"); far = g["far"]; base = 5*np.log10(far(z, 0, 0)); near = z < .06
k = lambda m, L: ((mu - 5*np.log10(far(z, m, L)))*w).sum()/w.sum()
g0 = k(.35, .65); save("worlds.dat", "z y e", *binned(z, mu - base - g0, err, 24))
save("worlds-lines.dat", "z a b c", x, *[5*np.log10(far(x, m, L)/far(x, 0, 0)) for m, L in ((1, 0), (.3, 0), (.35, .65))])
cols = []; tt = np.linspace(-14, 25, 400)
for m, L, n in ((.3, .7, "lam"), (.3, 0, "open"), (1, 0, "flat"), (4, 0, "big")):
    a = 1e-3; s = 1; y = []; step = 1e-4; line = [(0, 1e-3)]; time = 0; v2 = lambda a: m/a + L*a*a + 1 - m - L
    now = None
    while time < 3.2 and a < 4 and a > 5e-4:    # time in units of 1/H0
        sp = v2(a)
        if sp <= 1e-6: s = -1; sp = 1e-6
        a += s*np.sqrt(sp)*step; time += step
        if now is None and a >= 1: now = time
        line.append((time, a))
    line = np.array(line)[::60]; save(f"fate-{n}.dat", "t a", (line[:, 0] - now)*977.8/70, line[:, 1])
g = run("ch27-learn-freedom.py"); cols = []
for f in g["kinds"]: cols.append(g["fit"](f, g["one"], g["every"])[1].w().detach().numpy()[:541])
save("freedom.dat", "z a b c", g["grid"].numpy()[:541], *cols)

# chapter 28 : truth against answer, clean and dusty skies
torch.set_default_dtype(torch.float32)
g = run("ch28-mismatch.py"); net = g["train"](); cols = []
for k in (0, .1):
    q, m = g["universes"](220, g["dust"](k)); cols += [m.numpy(), g["answer"](net, q)[0].numpy()]
save("truth.dat", "m a n b", *cols)
