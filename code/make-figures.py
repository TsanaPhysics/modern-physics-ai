# writes the data files behind the figures (latex/figures/*.dat)
import contextlib, io, os, runpy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "latex", "figures")

def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(os.path.join(here, name))

def save(name, head, *cols):
    np.savetxt(os.path.join(out, name), np.column_stack(cols), fmt="%.5g", header=head, comments="")

d = run("ch01-learn-u.py")["data"]
J = lambda w: sum((v - w - v2)**2 for v, v2 in d) / len(d)
best = sum(v - v2 for v, v2 in d) / len(d)
ws = [best * (1 - 0.8**k) for k in range(0, 21)]
save("learn-u.dat", "w J", ws, [J(w) for w in ws])

g = run("ch02-learn-gamma.py")
save("muon-train.dat", "h y", *zip(*g["train"]))
save("muon-test.dat", "h y", *zip(*g["test"]))

from particles import make
p, beta, kind = make(600, seed=4)
for k, n in enumerate(("pion", "kaon", "proton")):
    save(f"{n}.dat", "p b", p[kind == k], beta[kind == k])

e = run("ch05-extrapolate.py")
b = torch.linspace(0, 0.99, 100).reshape(-1, 1)
save("gamma.dat", "b true net", b[:, 0], e["gamma"](b)[:, 0], e["net"](b).detach()[:, 0])

q = run("ch05-pinn.py")
t = torch.linspace(0, 100, 51).reshape(-1, 1)
f = lambda net: net(t / 50 - 1).detach()[:, 0]
save("pinn.dat", "t true plain physics", t[:, 0], torch.exp(-t / q["life"])[:, 0], f(q["plain"]), f(q["physics"]))
save("pinn-data.dat", "t y", q["t_data"][:, 0], q["N_data"][:, 0])
