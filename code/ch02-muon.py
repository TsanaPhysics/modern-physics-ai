import math

c = 3.00e8        # m/s
tau0 = 2.20e-6    # s
height = 10_000   # m
N0 = 1_000_000

print("u/c     gamma   no dilation   with dilation")
for beta in (0.900, 0.990, 0.998, 0.9995):
    gamma = 1 / math.sqrt(1 - beta**2)
    t = height / (beta * c)
    classic = N0 * math.exp(-t / tau0)
    real = N0 * math.exp(-t / (gamma * tau0))
    row = f"{beta:.4f} {gamma:7.2f} {classic:12.1f}"
    print(row, f"{real:15,.0f}")
