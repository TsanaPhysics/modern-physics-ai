import numpy as np
M = np.loadtxt("cms-dimuon.csv.gz", delimiter=",")[:, 6]
edge = 0.5*np.exp(0.008*np.arange(713))    # bins 0.8% wide in mass
mid = np.sqrt(edge[1:]*edge[:-1])
count = np.histogram(M, edge)[0]

def scan(count, used):                 # sigma of the excess everywhere
    z, far = np.zeros(len(count)), np.arange(-18, 19)
    for i in range(18, len(count) - 18):
        n, u = count[i + far], used[i + far]
        side, peak = (abs(far) > 4) & ~u, abs(far) <= 1
        if u[peak].any() or n[side].sum() < 50 or min(
                side[:18].sum(), side[19:].sum()) < 5: continue
        w = np.sqrt(np.maximum(n[side], 1))      # smooth neighbours
        c = np.polyfit(far[side], np.log(np.maximum(n[side], .5)), 2, w=w)
        b = np.exp(np.polyval(c, far[peak])).sum()
        s = n[peak].sum()                        # expected b, seen s
        z[i] = np.sign(s-b)*np.sqrt(2*(s*np.log(max(s, 1)/b) - s + b))
    return z

def hunt(count, limit=5):
    used, found = np.zeros(len(count), bool), []
    while True:
        z = scan(count, used); i = z.argmax()
        if z[i] < limit: return found, used
        found.append((mid[i], z[i]))
        used[max(0, i - 4):i + 5] = True

found, used = hunt(count)
wide = used | (mid > 70) & (mid < 110)           # leave out every bump
x, ok = np.log(mid), ~wide
w = np.sqrt(np.maximum(count, 1))
curve = np.polynomial.Chebyshev.fit(
    x[ok], np.log(np.maximum(count, .5))[ok], 25, w=w[ok])
smooth = np.exp(curve(x))              # a world with no particles

if __name__ == "__main__":
    print("order   mass (GeV)   sigma")
    for k, (m, z) in enumerate(found):
        print(f"{k+1:4d}{m:12.2f}{z:10.1f}")
    rng, none = np.random.default_rng(24), np.zeros(len(mid), bool)
    top = np.array([scan(rng.poisson(smooth), none).max()
                    for _ in range(1000)])
    print(f"\nno particles, 1000 tries: above 3 sigma "
          f"{100*(top > 3).mean():.0f}%, above 5 sigma {100*(top > 5).mean():.1f}%")
