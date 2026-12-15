import random
from math import cos, pi
random.seed(8)

def land():                            # one electron, one dot
    while True:
        x = random.random()
        if random.random() < cos(5*pi*x)**2:
            return x

bins, n = [0]*50, 0
for target in (10, 100, 3000, 20000):
    while n < target:
        bins[int(50*land())] += 1
        n += 1
    top = max(bins)
    row = "".join(" .:-=+*#%@"[9*b//top] for b in bins)
    print(f"{n:6d} |{row}|")
