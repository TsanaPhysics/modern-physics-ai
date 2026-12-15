import numpy as np
C = 0.0381                             # hbar^2 / 2m in eV nm^2 (electron)

def levels(U, x, count):               # energies that are allowed
    dx = x[1] - x[0]
    H = np.diag(U + 2*C/dx**2)
    H -= np.diag(np.full(len(x) - 1, C/dx**2), 1)
    H -= np.diag(np.full(len(x) - 1, C/dx**2), -1)
    return np.linalg.eigvalsh(H)[:count]

x = np.arange(-0.9995, 1.0, 0.001)     # nanometres
inside = abs(x) < 0.25                 # a well 0.50 nm wide
wells = {"hard walls": np.where(inside, 0, 1e6),
         "25 eV walls": np.where(inside, 0, 25.0),
         "spring": 0.5*90.5*x**2}      # k = 90.5 eV/nm^2
for name, U in wells.items():
    E = levels(U, x, 4)
    print(f"{name:12s}", "".join(f"{e:8.2f}" for e in E), " eV")
