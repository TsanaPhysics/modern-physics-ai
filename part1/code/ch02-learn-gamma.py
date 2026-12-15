# the machine finds gamma from simulated muon counts
import math, random
random.seed(2)

tau, u = 2.20, 299.4        # us, m/us (0.998c)
def count(h):               # simulated detector, 10000 muons
    p = math.exp(-h / (u * 15.82 * tau))
    return sum(random.random() < p for _ in range(10000)) / 10000

train = [(h, count(h)) for h in range(0, 5000, 500)]
test = [(h, count(h)) for h in range(6000, 11000, 1000)]

def model(h, g):
    return math.exp(-h / (u * g * tau))
def loss(data, g):
    return sum((model(h, g) - y)**2 for h, y in data) / len(data)

g, rate, d = 1.0, 200.0, 1e-4
for step in range(3000):
    slope = (loss(train, g + d) - loss(train, g - d)) / (2 * d)
    g = g - rate * slope

print("model      gamma  J(train)   J(test)")
for name, k in (("Newton", 1.0), ("learned", g)):
    a, b = loss(train, k), loss(test, k)
    print(f"{name:8s} {k:7.2f} {a:9.6f} {b:9.6f}")
