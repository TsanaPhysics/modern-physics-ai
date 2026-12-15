# simulated detector: momentum (GeV/c) and speed (v/c) of 3 particles
import numpy as np
MASS = np.array([0.1396, 0.4937, 0.9383])      # pion, kaon, proton, GeV

def make(n, seed):
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3, n)
    p = rng.uniform(0.3, 2.0, n)
    beta = p / np.sqrt(p**2 + MASS[kind]**2)
    beta = beta + rng.normal(0, 0.01, n)       # timing error
    return p, beta, kind
