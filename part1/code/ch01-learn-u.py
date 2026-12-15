# the machine finds Mina's train speed from data
import random
random.seed(1)

data = []
for _ in range(20):
    v = random.uniform(-30, 30)                 # Phum, m/s
    v2 = v - 25.0 + random.gauss(0, 1.0)        # Mina, m/s
    data.append((v, v2))

w = 0.0        # first guess for u
rate = 0.1     # learning rate
print("step      w       J")
for step in range(41):
    J = sum((v - w - v2)**2 for v, v2 in data) / len(data)
    slope = sum(-2 * (v - w - v2) for v, v2 in data) / len(data)
    if step % 10 == 0:
        print(f"{step:4d} {w:7.2f} {J:8.2f}")
    w = w - rate * slope
