import numpy as np
Z, N, perA, new = np.loadtxt("nuclei.csv", delimiter=",").T
keep = (Z + N >= 16) & (new == 0)      # known before 2017
A = Z + N
B = perA*A                             # total binding energy (MeV)

even = (Z % 2 == 0)*1.0 + (N % 2 == 0)*1.0 - 1     # +1, 0 or -1
terms = np.stack([A, -A**(2/3), -Z*(Z - 1)/A**(1/3),
                  -(A - 2*Z)**2/A, even/A**0.5], axis=1)
coef = np.linalg.lstsq(terms[keep], B[keep], rcond=None)[0]
miss = B - terms @ coef                # measured minus formula

for name, c in zip(("volume", "surface", "charge", "balance", "pairs"), coef):
    print(f"{name:8s}{c:7.2f} MeV")
print(f"{keep.sum()} nuclei, typical miss {miss[keep].std():.2f} MeV")
for name, z, n in (("Fe-56", 26, 30), ("Sn-132", 50, 82),
                   ("Pb-208", 82, 126), ("U-235", 92, 143)):
    i = np.flatnonzero((Z == z) & (N == n))[0]
    print(f"{name:7s} measured{B[i]:8.1f}  formula{B[i] - miss[i]:8.1f}")
