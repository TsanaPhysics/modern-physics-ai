import runpy
import numpy as np
m = runpy.run_path("ch18-sunlight.py")
E, sun, flux, power, q = (m[w] for w in ("E", "sun", "flux", "power", "q"))
kT = 0.02585                           # thermal energy at 300 K (eV)

def stacked(a, b):                     # two layers in series share one current
    top, low = (q*sun[(E >= x) & (E < y)].sum()*0.002
                for x, y in ((a, 9), (b, a)))
    I = np.linspace(0, 0.9999*min(top, low), 400)
    V = sum(kT*np.log((c - I)/(q*flux(300)[E >= g].sum()*0.002) + 1)
            for c, g in ((top, a), (low, b)))
    return 100*(I*V).max()/power

gaps = np.round(np.arange(0.6, 2.41, 0.05), 2)
plan = np.array([(a, b) for a in gaps for b in gaps if a > b + 0.04])
truth = np.array([stacked(a, b) for a, b in plan])

def alike(p, q):                       # nearby recipes give similar results
    d2 = ((p[:, None] - q[None])**2).sum(2)
    return 8**2*np.exp(-d2/(2*0.25**2))

def search(clever, tries, seed):       # true quality of the best recipe found
    rng = np.random.default_rng(seed)
    done, seen = list(rng.integers(len(plan), size=4)), []
    for t in range(tries):
        if t >= 4:
            K = alike(plan[done], plan[done])
            K += 0.5**2*np.eye(len(done))
            k = alike(plan, plan[done])
            mean = 25 + k @ np.linalg.solve(K, np.array(seen) - 25)
            known = (k*np.linalg.solve(K, k.T).T).sum(1)
            doubt = np.sqrt(8**2 - known + 1e-9)
            hope = mean + 2*doubt      # good or unknown
            done.append(int(hope.argmax()) if clever
                        else int(rng.integers(len(plan))))
        seen.append(truth[done[t]] + 0.5*rng.standard_normal())
    return truth[done[int(np.argmax(seen))]]

if __name__ == "__main__":
    i = truth.argmax()
    print(f"{len(plan)} recipes, the best is {truth[i]:.1f}% at {plan[i]} eV")
    print("experiments   at random   machine chooses")
    for tries in (5, 10, 15, 20, 40):
        a, b = (np.mean([search(c, tries, s) for s in range(50)])
                for c in (0, 1))
        print(f"{tries:7d}{a:14.1f}%{b:14.1f}%")
