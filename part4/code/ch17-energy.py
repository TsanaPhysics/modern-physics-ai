import numpy as np
table = np.loadtxt("nuclei.csv", delimiter=",")
B = {(int(z), int(n)): (z + n)*b for z, n, b, new in table}   # MeV
B[1, 0] = B[0, 1] = 0                  # single nucleons are not bound

reactions = {                          # (Z, N) before and after
 "U-235 + n -> Ba-141 + Kr-92 + 3n": ([(92, 143), (0, 1)],
                                      [(56, 85), (36, 56)] + 3*[(0, 1)]),
 "Ra-226 -> Rn-222 + He-4": ([(88, 138)], [(86, 136), (2, 2)]),
 "H-2 + H-3 -> He-4 + n": ([(1, 1), (1, 2)], [(2, 2), (0, 1)]),
 "H-2 + He-3 -> He-4 + H-1": ([(1, 1), (2, 1)], [(2, 2), (1, 0)]),
 "Fe-56 + Fe-56 -> Te-112": (2*[(26, 30)], [(52, 60)]),
 "Fe-56 -> Al-28 + Al-28": ([(26, 30)], 2*[(13, 15)]),
}
print("reaction                            energy out (MeV)  per nucleon")
for name, (before, after) in reactions.items():
    Q = sum(B[k] for k in after) - sum(B[k] for k in before)
    A = sum(z + n for z, n in before)
    print(f"{name:36s}{Q:12.1f}{Q/A:15.2f}")
