# writes the data files behind the figures (latex/figures/*.dat)
import contextlib, io, os, runpy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "latex", "figures")

def run(name):
    torch.set_default_dtype(torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(os.path.join(here, name))

def save(name, head, *cols):
    np.savetxt(os.path.join(out, name), np.column_stack(cols), fmt="%.5g", header=head, comments="")

# chapter 10 : spreading packet, and the learned step after many steps
p = run("ch10-packet.py"); x, k = p["x"], p["k"]
psi0 = np.exp(-x**2/(4*0.5**2) + 0j); psi0 /= np.sqrt((abs(psi0)**2).sum()*p["box"]/p["N"])
w = [abs(np.fft.ifft(np.exp(-1j*p["hbar"]*k**2/2*t)*np.fft.fft(psi0)))**2 for t in (0, 10, 20)]
s = abs(x) < 6
save("packet.dat", "x a b c", x[s][::2], *[v[s][::2] for v in w])
d = run("ch10-learn-step.py"); rows = []
a = b = d["start"]
for n in range(201):
    rows.append((n, np.linalg.norm(a)**2, np.linalg.norm(b)**2)); a, b = d["free"] @ a, d["keep"] @ b
save("rollout.dat", "n free keep", np.array(rows))

# chapter 11 : finite well states, and the learned ground state on its way
C = 0.0381; x = np.arange(-0.9995, 1.0, 0.001); U = np.where(abs(x) < 0.25, 0, 25.0)
H = np.diag(U + 2*C/1e-6) - np.diag(np.full(len(x)-1, C/1e-6), 1) - np.diag(np.full(len(x)-1, C/1e-6), -1)
E, V = np.linalg.eigh(H); s = abs(x) < 0.5
save("well.dat", "x a b c", x[s][::4], *[E[n] + 2.2*V[:, n][s][::4]*np.sign(V[700, n])/abs(V[:, n]).max() for n in range(3)])
print("finite well", E[:6].round(3), "outside", [(V[abs(x) > 0.25, n]**2).sum().round(4) for n in range(5)])
torch.manual_seed(11); g = run("ch11-learn-energy.py"); torch.manual_seed(11)
f = torch.randn(200, requires_grad=True); opt = torch.optim.Adam([f], lr=0.01); snaps = {}
for step in range(20001):
    e = g["energy"](f)
    if step in (0, 1000, 20000): snaps[step] = (f/f.norm()).detach().numpy()
    opt.zero_grad(); e.backward(); opt.step()
q = [v*np.sign(v[100])/abs(v).max() for v in snaps.values()]
save("shape.dat", "x a b c", g["x"].numpy(), *q)

# chapter 12 : a wave meeting a wall (E = 3 eV, 5 eV high, 0.3 nm wide)
K = 5.123; k1, k2, L = K*3**.5, K*2**.5, 0.3
M = np.array([[1, -1, -1, 0], [-1j*k1, -k2, k2, 0], [0, np.exp(k2*L), np.exp(-k2*L), -1], [0, k2*np.exp(k2*L), -k2*np.exp(-k2*L), -1j*k1]], complex)
r, a1, a2, t = np.linalg.solve(M, np.array([-1, -1j*k1, 0, 0], complex))
x = np.linspace(-1.2, 1.5, 541)
y = np.where(x < 0, np.exp(1j*k1*x) + r*np.exp(-1j*k1*x), np.where(x < L, a1*np.exp(k2*x) + a2*np.exp(-k2*x), t*np.exp(1j*k1*(x - L))))
save("tunnel.dat", "x p", x, abs(y)**2); print("T", abs(t)**2)
b = run("ch12-learn-barrier.py")
for name, lo, hi in (("narrow", .9, 1.1), ("wide", .5, 4.)):
    save(f"barrier-{name}.dat", "h w j", np.array([b["learn"](torch.linspace(lo, hi, 12), s) for s in range(20)]))

# chapter 13 : electron clouds of hydrogen as dots, and two lamps
rng = np.random.default_rng(13)
def cloud(f, size, n=1500):
    P = rng.uniform(-size, size, (400000, 3)); w = f(P)**2; keep = rng.random(len(P)) < w/w.max()*1.0
    return P[keep][:n]
R = lambda P: np.linalg.norm(P, axis=1)
for name, f, size in (("1s", lambda P: np.exp(-R(P)), 5), ("2s", lambda P: (2 - R(P))*np.exp(-R(P)/2), 12), ("2p", lambda P: P[:, 2]*np.exp(-R(P)/2), 12)):
    c = cloud(f, size); s = abs(c[:, 1]) < 99
    save(f"cloud-{name}.dat", "x z", c[:, 0], c[:, 2]); print(name, len(c))
grid = np.arange(570, 605, 0.25); bump = lambda p: np.exp(-(grid - p)**2/8)
save("lamps.dat", "l na he", grid, (bump(589.0) + bump(589.6))/1.9, bump(587.6))

# chapter 14 : energy and spread while the helium network learns
t = np.array(run("ch14-helium.py")["track"]); m = t[:2000].reshape(-1, 20, 2).mean(1)
save("helium.dat", "n e s", np.arange(len(m))*20 + 10, m[:, 0], m[:, 1])
