# writes the data files behind the figures (latex/figures/*.dat)
import contextlib, io, os, runpy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
out = os.path.join(here, "..", "latex", "figures")

def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(name)

def save(name, head, *cols):
    np.savetxt(os.path.join(out, name), np.column_stack(cols), fmt="%.5g", header=head, comments="")

# chapter 15 : chart of nuclei, binding per nucleon, what the formula misses
Z, N, b, new = np.loadtxt("nuclei.csv", delimiter=",").T; A = Z + N
save("chart.dat", "n z", N, Z)
magic = np.isin(Z, (20, 28, 50, 82)) | np.isin(N, (20, 28, 50, 82, 126))
save("chart-magic.dat", "n z", N[magic], Z[magic])
best = [(a, b[A == a].max()) for a in range(2, 239) if (A == a).any()]
save("binding.dat", "a b", np.array(best))
d = run("ch15-drop.py"); s = A >= 16
save("miss.dat", "n m", N[s], d["miss"][s])
g = run("ch15-learn-rest.py"); t = g["groups"]["first measured after 2016"]
for k in ("formula", "both"):
    save(f"new-{k}.dat", "a m", g["A"][t], (g["B"] - g["guesses"][k])[t])

# chapter 16 : 100 atoms rolling dice, and answers with and without stray carbon
rng = np.random.default_rng(4); left = 100; rows = [(0, 100, 100)]
for k in range(1, 61):
    left -= rng.binomial(left, 1 - 0.5**0.1); rows.append((k*570, left, 100*0.5**(k/10)))
save("dice.dat", "t n f", np.array(rows))
g = run("ch16-learn-age.py"); torch.manual_seed(5)
with torch.no_grad():
    for name, young in (("clean", 0.), ("dirty", .01)):
        age, x = g["count"](220, young); m, pm = g["answer"](x)
        save(f"age-{name}.dat", "t m", age/1000, m/1000)
    x = torch.linspace(0, 1, 2)

# chapter 17 : plasma pushed by 3, 4.5 and 5.2 cm
g = run("ch17-learn-control.py"); torch.manual_seed(1); cols = []
with torch.no_grad():
    for push in (3., 4., 5.):
        z, u, path = torch.tensor([push]), torch.zeros(1), [push]
        for k in range(80):
            want = g["PUSH"]*torch.tanh(g["policy"](torch.stack([(z + .05*torch.randn(1))/5, u/g["PUSH"]], 1))[:, 0])
            u = u + .5*(want - u); z = z + g["DT"]*(g["GROW"]*z + u); path.append(float(z))
        cols.append(np.clip(path, -2, 12))
save("plasma.dat", "t a b c", np.arange(81), *cols)

# chapter 18 : spectrum, efficiency of one layer, and the search
g = run("ch18-sunlight.py"); E = g["E"]; s = (E > .3) & (E < 4.2)
save("spectrum.dat", "e p", E[s][::12], (g["sun"]*E*g["q"])[s][::12])
gaps = np.arange(.4, 3.01, .04); save("gap.dat", "g e", gaps, [100*g["best"](x)/g["power"] for x in gaps])
m = run("ch18-learn-next.py"); tries = np.arange(5, 41)
save("search.dat", "n r m", tries, *[[np.mean([m["search"](c, t, s) for s in range(50)]) for t in tries] for c in (0, 1)])

# chapter 19 : what each neutron number adds, real and shuffled
m = run("ch19-magic.py"); rng = np.random.default_rng(19); n = np.arange(8, 156)
save("magic.dat", "n r s", n, m["two_lists"](m["miss"])[1][n], m["two_lists"](rng.permutation(m["miss"]))[1][n])

# chapter 18 : levels of 1, 2, 4, 8 and 24 wells in a row (0.30 nm wells, 0.12 nm walls, 12 eV)
C, dx, rows = 0.0381, 0.004, []
for col, n in enumerate((1, 2, 4, 8, 24)):
    x = np.arange(0, 1.2 + .42*n, dx); U = np.full(len(x), 12.0)
    for j in range(n):
        U[(x > .6 + .42*j) & (x < .9 + .42*j)] = 0
    H = np.diag(U + 2*C/dx**2) - np.diag(np.full(len(x)-1, C/dx**2), 1) - np.diag(np.full(len(x)-1, C/dx**2), -1)
    rows += [(col, e) for e in np.linalg.eigvalsh(H) if e < 12]
save("bands.dat", "c e", np.array(rows))
for col in range(5): print("wells", col, np.round([e for c, e in rows if c == col], 2))
