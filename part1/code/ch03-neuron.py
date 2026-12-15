# one tanh neuron learns to add velocities (c = 1)
import numpy as np
rng = np.random.default_rng(3)

u, v2 = rng.uniform(-0.95, 0.95, (2, 200))
v = (u + v2) / (1 + u * v2)               # correct answers

def train(x1, x2, rate=0.2, steps=5000):
    w1 = w2 = 0.0
    for _ in range(steps):
        y = np.tanh(w1 * x1 + w2 * x2)    # the neuron
        e = 2 * (y - v) * (1 - y**2)      # chain rule
        w1 -= rate * np.mean(e * x1)
        w2 -= rate * np.mean(e * x2)
    y = np.tanh(w1 * x1 + w2 * x2)
    return w1, w2, np.abs(y - v).max()

print("input        w1     w2   worst error")
w1, w2, err = train(u, v2)
print(f"velocity  {w1:5.3f}  {w2:5.3f}   {err:.5f}")
w1, w2, err = train(np.arctanh(u), np.arctanh(v2))
print(f"rapidity  {w1:5.3f}  {w2:5.3f}   {err:.5f}")
