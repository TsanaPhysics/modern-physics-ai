import runpy
import numpy as np
m = runpy.run_path("ch19-magic.py")
two_lists, peaks, miss, Z, N = (m[k] for k in
                                ("two_lists", "peaks", "miss", "Z", "N"))
rng = np.random.default_rng(19)

def trial(y):              # learn one half, test the other
    half = rng.random(len(y)) < 0.5
    p, n = two_lists(y, half)
    rest = (y - p[Z] - n[N])[~half]
    left = (rest**2).mean()/(y[~half]**2).mean()
    return peaks(n, N)[0][0], 100*(1 - left)

real = np.array([trial(miss) for k in range(100)])
fake = np.array([trial(rng.permutation(miss)) for k in range(100)])
print("                        tallest peak   explained in the unseen half")
for name, t in (("real data", real), ("shuffled", fake)):
    lo, hi = t.min(0), t.max(0)
    print(f"{name:12s}{lo[0]:13.1f} to{hi[0]:4.1f} MeV{lo[1]:16.0f} to{hi[1]:3.0f}%")
