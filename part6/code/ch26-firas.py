import numpy as np
h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.0
line, seen, err = np.loadtxt("firas.csv", delimiter=",", skiprows=1).T

def glow(T, line=line):                # Planck's law, MJy/sr
    f = 100 * c * line                 # waves per cm -> hertz
    return 2*h*f**3/c**2 / np.expm1(h*f/k/T) * 1e20

def miss(T):                           # total squared miss
    return (((seen - glow(T)) / (err/1000))**2).sum()

if __name__ == "__main__":
    T = np.arange(2.70, 2.75, 0.0001)
    best = T[np.argmin([miss(t) for t in T])]
    gap = np.median(abs(seen - glow(best))) / seen.max()
    print(f"best temperature        {best:.4f} K")
    print(f"total miss, {len(line)} points   {miss(best):.0f}")
    print(f"typical gap             {1e6*gap:.0f} millionths of the peak")
    print(f"total miss at 2.726 K   {miss(2.726):.0f}")
