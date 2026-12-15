import math

m = 0.938272           # proton rest energy, GeV
c = 299_792_458        # m/s
print("K (GeV)     gamma          v/c   c - v (m/s)")
for K in (0.16, 2.0, 25.0, 450.0, 6800.0):
    g = 1 + K / m
    beta = math.sqrt(1 - 1 / g**2)
    # exact form that avoids rounding loss
    gap = c / (g**2 * (1 + beta))
    print(f"{K:7.2f} {g:9.2f} {beta:12.8f} {gap:13,.1f}")
