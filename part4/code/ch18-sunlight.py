import numpy as np
h, c, k, q = 6.626e-34, 2.998e8, 1.381e-23, 1.602e-19
E = np.arange(0.05, 8.0, 0.002)        # photon energy (eV)

def flux(T):                           # photons per m2, s and eV (chapter 6)
    return 2*np.pi*(E*q)**2/(h**3*c**2)/(np.exp(E*q/(k*T)) - 1)*q

sun = flux(5772)*(6.957e8/1.496e11)**2       # at the Earth, above the air
power = (sun*E*q).sum()*0.002

def best(gap, top=9):          # best power (W/m2)
    use = (E >= gap) & (E < top)
    I = q*sun[use].sum()*0.002       # one each
    I0 = q*flux(300)[E >= gap].sum()*0.002   # given back
    V = np.linspace(0, gap, 800)
    return (V*(I - I0*(np.exp(q*V/(k*300)) - 1))).max()

if __name__ == "__main__":
    print(f"sunlight above the air {power:.0f} W/m2")
    print("gap (eV)   too red   wasted as heat   best electricity")
    for name, gap in (("Ge", .67), ("Si", 1.12), ("GaAs", 1.42),
                      ("CdSe", 1.74), ("GaN", 3.4)):
        red = (sun*E*q)[E < gap].sum()*0.002/power
        heat = (sun*(E - gap)*q)[E >= gap].sum()*0.002/power
        print(f"{name:5s}{gap:4.2f}{100*red:9.0f}%{100*heat:13.0f}%"
              f"{100*best(gap)/power:17.1f}%")
