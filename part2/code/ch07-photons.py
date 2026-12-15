HC, E = 1240, 1.602e-19                # eV nm, joule per eV
work = 2.46                            # sodium, eV
lights = (("red laser", 650, 1.0), ("green laser", 532, 0.005),
          ("blue LED", 450, 0.005), ("UV lamp", 300, 0.000001))

print("light         W        photon (eV)  photons/s   Kmax (eV)")
for name, lam, power in lights:
    photon = HC / lam
    rate = power / (photon * E)
    K = photon - work
    out = f"{K:.2f}" if K > 0 else "none"
    print(f"{name:12s}{power:9.0e}{photon:10.2f}{rate:14.1e}",
          f"{out:>9s}")
