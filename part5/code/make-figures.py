# writes the data files behind the figures (latex/figures/*.dat)
import contextlib, io, os, runpy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
out = os.path.join(here, "..", "latex", "figures")

def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(name)

def save(name, head, *cols):
    np.savetxt(os.path.join(out, name), np.column_stack(cols), fmt="%.5g", header=head, comments="")

# chapter 20 : laws left after each new reaction
g = run("ch20-learn-laws.py")
more = "K+ n > K0 p; p p > n K+ Sigma+; pi- p > pi- p pi+ pi-; K- p > Lambda pi+ pi-"
R = np.array([g["row"](t) for t in (g["STRONG"].replace("\n", ";") + ";" + more).split(";")])[:, :10]
save("laws.dat", "n k", np.arange(len(R) + 1), [10] + [10 - np.linalg.matrix_rank(R[:i + 1]) for i in range(len(R))])

# chapter 21 : energy curve of the Higgs field, and error with more data
h = np.linspace(-330, 330, 133); v, lam = 246., 125.1**2/2/246**2
save("hat.dat", "h u", h, lam/4*(h*h - v*v)**2/1e8)
rows = [[float(x.rstrip("%")) for x in line.split()] for line in open("output/ch21-learn-symmetry.txt").readlines()[2:]]
save("symmetry.dat", "n rawlab rawmove invlab invmove", np.array(rows))

# chapter 22 and cover : muon pair spectrum ; best cut
M = np.loadtxt("cms-dimuon.csv.gz", delimiter=",")[:, 6]
edge = np.exp(np.linspace(np.log(0.4), np.log(200), 311)); n = np.histogram(M, edge)[0]; mid = np.sqrt(edge[1:]*edge[:-1])
save("dimuon.dat", "m n", mid, np.maximum(n, .5))
g = run("ch22-learn-higgs.py"); cuts = np.arange(0, .965, .02)
save("cut.dat", "c z zz", cuts, [g["row"](c)[2] for c in cuts], [g["row"](c)[3] for c in cuts])

# chapter 23 : survival against distance ; answers of the two networks
g = run("ch23-oscillate.py"); km = np.exp(np.linspace(np.log(.3), np.log(400), 260))
save("survive.dat", "d a b", km, g["survive"](km, 4.0), [g["survive"](x, g["energy"][:20000]).mean() for x in km])
g = run("ch23-learn-angle.py")
save("angle.dat", "t a b", np.arange(90) + .5, 100*g["chance"][0], 100*g["chance"][1])

# chapter 24 : sigma at every mass ; an empty window after each selection
g = run("ch24-scan.py"); mid, used = g["mid"], g["used"]; z = g["scan"](g["count"], used)
for m, _ in g["found"]:                # each bump with the other bumps covered
    own = abs(np.log(mid/m)) < .033; others = used & ~own
    z = np.where(own, np.maximum(z, g["scan"](g["count"], others)), z)
save("scan.dat", "m z", mid, np.maximum(z, 1))
g = run("ch24-no-label.py"); b = np.linspace(10.8, 18, 37); cols = []
for view in (g["safe"], g["leaky"]):
    m, inside, edge, good = g["choose"](view, 13.5, 14.5); cols.append(np.histogram(m[good], b)[0])
save("empty.dat", "m a b", (b[1:] + b[:-1])/2, *cols)
