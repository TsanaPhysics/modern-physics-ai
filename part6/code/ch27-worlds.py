import numpy as np
z, mu, err = np.loadtxt("supernovae.csv", delimiter=",", skiprows=1).T
add = np.trapezoid

def H(z, m, L):                        # expansion rate, today = 1
    return np.sqrt(m*(1+z)**3 + (1-m-L)*(1+z)**2 + L)

def far(z, m, L):                      # distance, in units of c/H0
    u = np.linspace(0, 1, 400)[:, None] * z
    x, k = add(1/H(u, m, L), u, axis=0), 1 - m - L
    if k > 1e-9: x = np.sinh(np.sqrt(k)*x)/np.sqrt(k)
    if k < -1e-9: x = np.sin(np.sqrt(-k)*x)/np.sqrt(-k)
    return (1+z) * x

def miss(m, L):                        # total squared miss, free scale
    g, w = mu - 5*np.log10(far(z, m, L)), 1/err**2
    return (w*(g - (w*g).sum()/w.sum())**2).sum()

def age(m, L, H0=70):                  # billions of years since a = 0
    a = np.linspace(1e-6, 1, 200001)
    return 977.8/H0 * add(1/(a*H(1/a - 1, m, L)), a)

if __name__ == "__main__":
    print(f"{len(z)} supernovae    matter  Lambda    miss   age (Gyr)")
    for name, m, L in (("matter only", 1, 0), ("empty", 0, 0),
                       ("matter we can weigh", .3, 0),
                       ("with Lambda", .3, .7)):
        print(f"{name:20s}{m:10.2f}{L:8.2f}{miss(m, L):8.0f}"
              f"{age(m, L):10.1f}")
    grid = np.arange(.2, .5, .001)
    J = np.array([miss(m, 1 - m) for m in grid]); ok = grid[J < J.min() + 1]
    print(f"best flat world: matter {grid[J.argmin()]:.3f}"
          f" (from {ok[0]:.3f} to {ok[-1]:.3f}), miss {J.min():.0f}")
