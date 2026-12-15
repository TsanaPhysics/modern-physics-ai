import numpy as np
rng = np.random.default_rng(10)
N = 32                                 # points on a ring
k = 2*np.pi*np.fft.fftfreq(N)
U = np.fft.ifft(np.exp(-1j*k**2)[:, None]*np.fft.fft(np.eye(N), axis=0), axis=0)

def waves(n):                          # random waves, total probability 1
    a = rng.normal(size=(N, n)) + 1j*rng.normal(size=(N, n))
    return a / np.linalg.norm(a, axis=0)

before = waves(400)                    # now, and one step later
noise = rng.normal(size=(N, 400)) + 1j*rng.normal(size=(N, 400))
after = U @ before + 0.02*noise

free = after @ np.linalg.pinv(before)  # any matrix allowed
L, size, R = np.linalg.svd(free)
keep = L @ R                           # nearest that keeps total

x = np.arange(N)
start = np.exp(-(x - 16)**2/8 + 0j); start /= np.linalg.norm(start)
print("steps   total(free)  total(keep)  overlap(free)  overlap(keep)")
for n in (1, 10, 50, 200):
    true, a, b = [np.linalg.matrix_power(M, n) @ start for M in (U, free, keep)]
    right = lambda v: abs(np.vdot(true, v))**2 / np.linalg.norm(v)**2
    print(f"{n:4d}{np.linalg.norm(a)**2:13.3f}{np.linalg.norm(b)**2:13.3f}"
          f"{right(a):14.3f}{right(b):14.3f}")
