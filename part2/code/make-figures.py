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

# chapter 6 : spectra in units of 1e13 W/m^3, wavelength in nm
p = run("ch06-planck.py")["planck"]
lam = np.linspace(100, 3000, 146)
save("spectra.dat", "l a b c", lam, *[[p(x*1e-9, T)/1e13 for x in lam] for T in (3000, 4000, 5000)])
rj = 2*np.pi*2.998e8*1.381e-23*5000/(lam*1e-9)**4/1e13
save("rj.dat", "l y", lam[rj < 6], rj[rj < 6])

q = run("ch06-learn-t.py")
l = torch.logspace(np.log10(0.8), np.log10(12.0), 80)
ref = q["log_planck"](l, q["t_true"])
rel = lambda law, name: torch.exp(law(l, q["results"][name][0]) + q["results"][name][1] - ref)
save("rubens.dat", "l wien planck", l, rel(q["log_wien"], "Wien"), rel(q["log_planck"], "Planck"))
for part in ("train", "test"):
    x = q[part]
    save(f"rubens-{part}.dat", "l y", x, torch.exp(q["y_" + part] - q["log_planck"](x, q["t_true"])))

# chapter 7 : fits from resampled data
b = run("ch07-learn-h.py")
x = np.linspace(4, 20, 33)
lines = b["fits"][:, :1]*x + b["fits"][:, 1:]
save("boot.dat", "f lo hi mid true", x, lines.mean(0) - 2*lines.std(0), lines.mean(0) + 2*lines.std(0), lines.mean(0), 0.1*b["h_true"]*x - b["work"])
save("boot-data.dat", "f V", b["f"], b["V"])

# chapter 8 : landing dots and the loss curve
rng = np.random.default_rng(8)
def land(n):
    x = rng.random(8*n); x = x[rng.random(8*n) < np.cos(5*np.pi*x)**2][:n]
    return x, rng.random(n)
for n in (30, 300, 3000):
    save(f"dots{n}.dat", "x y", *land(n))
d = run("ch08-learn-lambda.py")
g = torch.linspace(2.6, 9, 321)
save("likelihood.dat", "lam J", g, [d["loss"](v).item() for v in g])

# chapter 9 : two screens with 50 electrons each
torch.manual_seed(3)
s = run("screen.py")
counts, wave = s["make"](2, 50, 10.0, 10.1)
save("screens.dat", "x flat wave", torch.arange(64) + 0.5, counts[0], counts[1])
