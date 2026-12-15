from math import exp, pi
h, c, k = 6.626e-34, 2.998e8, 1.381e-23

def planck(lam, T):                    # Planck law, equation 6.6
    return 2*pi*h*c**2 / lam**5 / (exp(h*c/(lam*k*T)) - 1)

print(" T (K)   peak (nm)   visible")
for T in (310, 1973, 2700, 4000, 5772, 10000):
    step = 1e-9 if T > 1000 else 1e-8
    lams = [step*(i + 0.5) for i in range(20, 60000)]
    spectrum = [planck(x, T) for x in lams]
    peak = lams[spectrum.index(max(spectrum))]
    seen = sum(planck(x, T) for x in lams if 380e-9 < x < 750e-9)
    print(f"{T:6d} {peak*1e9:10.0f} {100*seen/sum(spectrum):9.1f}%")
