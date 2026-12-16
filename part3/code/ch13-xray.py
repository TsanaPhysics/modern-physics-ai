import numpy as np
Z = np.array([13, 20, 22, 26, 29, 30, 42, 47])       # Al ... Ag
keV = np.array([1.487, 3.692, 4.511, 6.404, 8.048, 8.639,
                17.479, 22.163])       # measured K-alpha lines
slope, start = np.polyfit(Z, np.sqrt(1000*keV), 1)
print(f"slope^2 = {slope**2:.2f} eV   (hydrogen rule: 10.20)")
print(f"charge hidden by inner electron = {-start/slope:.2f}")

for line in (6.930, 8.398, 10.551):    # three unknown samples
    z = (np.sqrt(1000*line) - start)/slope
    print(f"line at {line:6.3f} keV -> Z = {z:.2f}")
