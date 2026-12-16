v, mh = 246.0, 125.1                   # GeV, from experiment
lam = mh**2/(2*v**2)                   # shape of the energy curve

def slope(h):                          # of energy lam/4*(h*h - v*v)**2
    return lam*h*(h*h - v*v)

print("start       end")
for start in (0.0, 0.001, -0.001):
    h = start
    for step in range(5000):
        h -= 1e-5*slope(h)             # roll downhill
    print(f"{start:+.3f}  {h:+8.1f} GeV")

print("\nparticle  grip on field   mass = grip*246/1.414")
for name, y in (("electron", 2.94e-6), ("muon", 6.07e-4),
                ("bottom", 0.0241), ("top", 0.992)):
    print(f"{name:9s}{y:12.2e}{y*v/2**0.5:15.4g} GeV")
