R = 1.09678e7                          # Rydberg, hydrogen (1/m)
AIR = 1.00028                          # shorter in air
measured = {3: 656.28, 4: 486.13, 5: 434.05, 6: 410.17}

print("jump     energy (eV)  wavelength (nm)  measured (nm)")
for n, seen in measured.items():
    lam = 1e9 / (R*(1/2**2 - 1/n**2)) / AIR
    E = 1239.84 / (lam*AIR)
    print(f"{n} to 2{E:13.3f}{lam:16.2f}{seen:15.2f}")
