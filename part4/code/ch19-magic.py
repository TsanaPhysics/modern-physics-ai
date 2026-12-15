import numpy as np
Z, N, perA, new = np.loadtxt("nuclei.csv", delimiter=",").T
A = Z + N
s = (Z >= 8) & (N >= 8)
Z, N, A, B = Z[s].astype(int), N[s].astype(int), A[s], (perA*A)[s]
even = (Z % 2 == 0)*1.0 + (N % 2 == 0)*1.0 - 1
terms = np.stack([A, -A**(2/3), -Z*(Z - 1)/A**(1/3),
                  -(A - 2*Z)**2/A, even/A**0.5], axis=1)
miss = B - terms @ np.linalg.lstsq(terms, B, rcond=None)[0]

def two_lists(y, use=slice(None), smooth=3.0):   # y is about p[Z] + n[N]
    a, b = Z.max() + 1, N.max() + 1
    rows = np.zeros((len(y), a + b))
    rows[np.arange(len(y)), Z] = rows[np.arange(len(y)), a + N] = 1
    rows, y = rows[use], y[use]
    bend = np.zeros((a + b, a + b))    # neighbours should not differ wildly
    for i in [*range(9, a - 1), *range(a + 9, a + b - 1)]:
        bend[i, i-1:i+2] = 1, -2, 1
    M = np.vstack([rows, smooth**0.5*bend, 1e-3*np.eye(a + b)])
    both = np.linalg.lstsq(M, np.append(y, np.zeros(2*(a + b))), rcond=None)[0]
    return both[:a], both[a:]

def peaks(v, which, w=4):              # how far each number sticks out (MeV)
    up = np.full(len(v), -9.0)
    many = np.bincount(which, minlength=len(v)) >= 5   # enough nuclei to judge
    ok = [i for i in range(w, len(v) - w) if many[i-w:i+w+1].all()]
    for i in ok:
        up[i] = v[i] - (v[i - w] + v[i + w])/2
    top = [i for i in ok if up[i] == up[i-w:i+w+1].max()]
    found = [(round(float(up[i]), 1), i) for i in top]
    return sorted(found, reverse=True)

if __name__ == "__main__":
    p, n = two_lists(miss)
    for name, v, which in (("protons", p, Z), ("neutrons", n, N)):
        found = "   ".join(f"{i} ({h})" for h, i in peaks(v, which)[:5])
        print(f"{name:9s} {found}")
