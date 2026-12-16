import numpy as np
z, mu, err = np.loadtxt("supernovae.csv", delimiter=",", skiprows=1).T
see = z < 0.8                          # the machine never sees the rest

def cost(f, use):                      # mean squared miss
    with np.errstate(all="ignore"):
        g = mu - 5*np.log10(f)         # one free number: the scale
    if not np.isfinite(g).all(): return np.inf
    w = 1/err**2
    g0 = (w*g)[see].sum() / w[see].sum()
    return (w*np.minimum(abs(g - g0), 99)**2)[use].mean()

ONE = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log}
TWO = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}

def grow(most):                        # every formula up to a given size
    size, seen = {1: [("z", z), ("1", np.ones_like(z)),
                      ("2", 2*np.ones_like(z))]}, set()
    for n in range(2, most + 1):
        new = []
        with np.errstate(all="ignore"):
            for s, v in size[n-1]:
                new += [(f"{k}({s})", f(v)) for k, f in ONE.items()]
            for i in range(1, n - 1):
                for s, v in size[i]:
                    for t, u in size[n-1-i]:
                        new += [(f"({s}{k}{t})", f(v, u))
                                for k, f in TWO.items()
                                if not (k in "+*" and s > t)]
        size[n] = []
        for s, v in new:               # keep one copy of equal formulas
            if not (abs(v) < 1e9).all(): continue
            key = np.round(v[::80], 9).tobytes()
            if key not in seen:
                seen.add(key); size[n].append((s, v))
    return size

if __name__ == "__main__":
    size, best = grow(7), np.inf
    print(f"{sum(map(len, size.values()))} formulas tried")
    print("size   miss seen   miss unseen   distance = scale times")
    for n, group in size.items():
        s, v = min(group, key=lambda g: cost(g[1], see))
        if cost(v, see) < best - 1e-9:
            best = cost(v, see)
            print(f"{n:4d}{best:12.3f}{cost(v, ~see):14.3f}   {s}")
