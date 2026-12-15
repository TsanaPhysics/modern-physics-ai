import numpy as np
rng = np.random.default_rng(7)
h_true, work = 4.136, 2.46                       # 1e-15 eV s, eV (sodium)

f = np.linspace(6.5, 10.0, 8)                    # 1e14 Hz
V = 0.1*h_true*f - work + rng.normal(0, 0.05, 8) # stopping voltage, volt

def fit(f, V):                                   # bottom of the bowl, solved exactly
    slope = ((f - f.mean())*(V - V.mean())).sum() / ((f - f.mean())**2).sum()
    return slope, V.mean() - slope*f.mean()

slope, cut = fit(f, V)
print(f"one fit    h = {10*slope:.2f}e-15 eV s   work = {-cut:.2f} eV")

fits = []
for i in range(2000):                  # learn from resampled data
    pick = rng.integers(0, 8, 8)
    if len(set(pick)) > 2:
        fits.append(fit(f[pick], V[pick]))
fits = np.array(fits)
print(f"bootstrap  h = {10*fits[:,0].mean():.2f} +- {10*fits[:,0].std():.2f}"
      f"        work = {-fits[:,1].mean():.2f} +- {fits[:,1].std():.2f}")
for x in (8.0, 12.0, 20.0):
    guess = fits[:,0]*x + fits[:,1]
    print(f"f = {x:4.1f}e14 Hz   V = {guess.mean():.2f} +- {guess.std():.2f}"
          f"   true {0.1*h_true*x - work:.2f}")
