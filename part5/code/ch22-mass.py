import numpy as np
D = np.loadtxt("cms-dimuon.csv.gz", delimiter=",").T
pt, eta, phi = D[[0, 3]], D[[1, 4]], D[[2, 5]]   # two muons each
px, py = pt*np.cos(phi), pt*np.sin(phi)
pz = pt*np.sinh(eta)
E = np.sqrt(px**2 + py**2 + pz**2 + 0.1057**2)   # GeV, c = 1

add = lambda q: q.sum(0)               # muon 1 + muon 2
M = np.sqrt(add(E)**2 - add(px)**2 - add(py)**2 - add(pz)**2)

print(f"{len(M)} collisions, the first pair has M = {M[0]:.1f} GeV\n")
print("look between      pairs   middle mass   table")
for low, high, name, true in ((2.9, 3.3, "J/psi", 3.097),
                              (9.2, 9.7, "Upsilon", 9.460),
                              (86, 96, "Z", 91.19)):
    m = M[(M > low) & (M < high)]
    print(f"{low:5.1f} to {high:4.1f} GeV{len(m):7d}"
          f"{np.median(m):11.2f}     {true:6.3f} {name}")
