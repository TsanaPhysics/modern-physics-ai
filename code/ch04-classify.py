# which particle is it? a softmax classifier with no hidden layer
import numpy as np
from particles import make

def features(p, beta, use_mass):
    if use_mass:
        x = [p**2 * (1 / beta**2 - 1)]         # (mc^2)^2
    else:
        x = [p, beta]
    return np.array(x)

def run(use_mass):
    p, beta, kind = make(3000, seed=4)
    x = features(p, beta, use_mass)
    mean, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True)
    x = np.vstack([(x - mean) / sd, np.ones(3000)])
    W, goal = np.zeros((3, len(x))), np.eye(3)[kind].T
    for _ in range(5000):
        s = np.exp(W @ x)
        prob = s / s.sum(0)                    # softmax
        W -= 1.0 * (prob - goal) @ x.T / 3000
    p, beta, kind = make(3000, seed=5)         # new particles
    x = (features(p, beta, use_mass) - mean) / sd
    guess = (W @ np.vstack([x, np.ones(3000)])).argmax(0)
    return np.mean(guess == kind)

print(f"p and speed   {100 * run(False):.1f}% correct")
print(f"mass formula  {100 * run(True):.1f}% correct")
