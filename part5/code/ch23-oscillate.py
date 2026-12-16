import numpy as np
rng = np.random.default_rng(23)
S12, S13 = 0.307, 0.0217               # PDG 2026: mixing strengths
D21, D31 = 7.60e-5, 2.52e-3            # mass-squared gaps (eV^2)

def survive(km, MeV):                  # chance to stay electron type
    wave = lambda gap: np.sin(1267*gap*km/MeV)**2
    fast = 4*S13*(1 - S13)*wave(D31)
    slow = (1 - S13)**2*4*S12*(1 - S12)*wave(D21)
    return 1 - fast - slow

energy = np.clip(rng.normal(3.8, 1.3, 100000), 1.8, 8)
print("from reactor   at 4 MeV   averaged over energy")
for km in (0, 1.6, 52.5, 180, 5000):
    print(f"{km:8.1f} km{survive(km, 4.0):12.2f}"
          f"{survive(km, energy).mean():14.2f}")
