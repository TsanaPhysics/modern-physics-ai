import numpy as np
STRONG = """p p > p n pi+; pi- p > K0 Lambda; pi+ p > K+ Sigma+
pi- p > K+ Sigma-; K- p > K+ Xi-; K- p > K+ K0 Omega-; K- p > K0bar n"""
WEAK = """n > p e- nuebar; pi+ > mu+ numu; mu- > e- nuebar numu
Lambda > p pi-; K0 > pi+ pi-; Xi- > Lambda pi-; nuebar p > n e+"""
MIXED = "numu > nue"                   # neutrinos change on the way
NAMES = ("p n Lambda Sigma+ Sigma- Xi- Omega- pi+ K+ K0 "
         "e- mu- nue numu").split()
ANTI = {"pi-": "pi+", "K-": "K+", "e+": "e-", "mu+": "mu-",
        "K0bar": "K0", "nuebar": "nue", "pbar": "p"}

def row(reaction):                     # what appears minus what vanishes
    r = np.zeros(len(NAMES))
    for side, sign in zip(reaction.split(">"), (-1, 1)):
        for x in side.split():
            if x in ANTI: r[NAMES.index(ANTI[x])] -= sign
            elif x in NAMES: r[NAMES.index(x)] += sign
    return r

def laws(text, names):                 # charges nothing changes
    R = np.array([*map(row, text.replace("\n", ";").split(";"))])
    _, size, V = np.linalg.svd(R[:, :names])
    return V[(size > 1e-9).sum():]     # each row: one charge

strong = laws(STRONG, 10)
every = laws(STRONG + ";" + WEAK, 14)
mixed = laws(STRONG + ";" + WEAK + ";" + MIXED, 14)
print("laws found: strong only", len(strong), "| all", len(every),
      "| with neutrino mixing", len(mixed))

# tell the machine what is inside p, n and Lambda (u, d, s quarks)
known = np.array([[2, 1, 0], [1, 2, 0], [1, 1, 1]])
inside = strong.T @ np.linalg.solve(strong.T[:3], known)
print("\nparticle    u   d   s   (minus = antiquark)")
for name, q in zip(NAMES[3:10], inside[3:]):
    print(f"{name:9s}" + "".join(f"{round(x):4d}" for x in q))

print("\nnever used in training        strong   any force")
for t in ("K+ n > K0 p", "p p > n K+ Sigma+", "pi- p > n K0",
          "p > e+ pi0", "n > p pi-", "mu- > e- gamma"):
    a, b = row(t)[:10], row(t)
    ok = [np.abs(strong @ a).max() < 1e-9 and not b[10:].any(),
          np.abs(every @ b).max() < 1e-9]
    print(f"{t:28s}", "".join(f"{'allowed' if k else 'no':10s}" for k in ok))
