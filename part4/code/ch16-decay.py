import numpy as np
rng = np.random.default_rng(16)
half_life = 5700                       # carbon-14 (years)
step = 570                             # look once every tenth of that
chance = 1 - 0.5**(step/half_life)     # chance to decay in one step

print("years     100 atoms   10,000 atoms   formula")
small, large = 100, 10000
for k in range(0, 31):
    if k % 5 == 0:
        left = 0.5**(k*step/half_life)
        print(f"{k*step:5d}{small:9d}%{large/100:13.1f}%{100*left:10.1f}%")
    small -= rng.binomial(small, chance)     # each atom rolls
    large -= rng.binomial(large, chance)
