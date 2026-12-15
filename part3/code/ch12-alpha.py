from math import acos, exp, log, pi, sqrt
year = 3.156e7
#         Z left  A left  E (MeV)  measured half-life (s)
nuclei = {"Th-232": (88, 228, 4.08, 1.40e10*year),
          "U-238":  (90, 234, 4.27, 4.47e9*year),
          "Ra-226": (86, 222, 4.87, 1600*year),
          "Po-210": (82, 206, 5.41, 138*86400),
          "Po-212": (82, 208, 8.95, 3.0e-7)}

print("nucleus   E (MeV)  chance per hit  half-life (s)  measured (s)")
for name, (Z, A, E, real) in nuclei.items():
    R = 1.2*(A**(1/3) + 4**(1/3))          # wall starts here (fm)
    b = 2*Z*1.44 / E                       # wall ends here (fm)
    m = 3727*A/(A + 4)                     # moving mass (MeV)
    s = sqrt(R/b)
    G = 2*sqrt(2*m*E)/197.3*b*(acos(s) - s*sqrt(1 - s*s))
    hits = 3e23*sqrt(2*E/m) / (2*R)        # hits per second
    life = log(2) / (hits*exp(-G))
    print(f"{name:8s}{E:8.2f}{exp(-G):15.0e}"
          f"{life:15.0e}{real:14.0e}")
