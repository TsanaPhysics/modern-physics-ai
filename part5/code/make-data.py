# rebuilds the two data files from the CERN Open Data downloads (both CC0)
#   https://opendata.cern.ch/record/545  -> Dimuon_DoubleMu.csv
#   https://opendata.cern.ch/record/328  -> atlas-higgs-challenge-2014-v2.csv.gz
# usage:  python make-data.py Dimuon_DoubleMu.csv atlas-higgs-challenge-2014-v2.csv.gz
import csv, gzip, sys
import numpy as np

def save(name, lines):
    with gzip.GzipFile(name, "wb", 9, mtime=0) as g:
        g.write(("\n".join(lines) + "\n").encode())

# CMS: two muons per line (pt, eta, phi) and the pair mass given by CMS
with open(sys.argv[1]) as f:
    rows = [[float(r[c]) for c in "pt1 eta1 phi1 pt2 eta2 phi2 M".split()] for r in csv.DictReader(f)]
save("cms-dimuon.csv.gz", (f"{r[0]:.5g},{r[1]:.4f},{r[2]:.4f},{r[3]:.5g},{r[4]:.4f},{r[5]:.4f},{r[6]:.5g}" for r in rows))

# ATLAS: 40,000 events to train on, 40,000 to test on, weights rescaled to the full sample
COLS = """DER_mass_MMC DER_mass_vis DER_mass_transverse_met_lep DER_deltar_tau_lep DER_pt_ratio_lep_tau
DER_met_phi_centrality DER_pt_h DER_sum_pt PRI_tau_pt PRI_jet_num DER_mass_jet_jet DER_deltaeta_jet_jet""".split()
with gzip.open(sys.argv[2], "rt") as f:
    rows = [(r["KaggleSet"], r["Label"] == "s", float(r["Weight"]), [float(r[c]) for c in COLS]) for r in csv.DictReader(f)]
part, higgs = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
weight, x = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
rng = np.random.default_rng(22); lines = []
for k, kind in enumerate("tv"):
    j = rng.choice(np.flatnonzero(part == kind), 40000, replace=False)
    w = weight[j].copy()
    for lab in (True, False):
        w[higgs[j] == lab] *= weight[higgs == lab].sum()/w[higgs[j] == lab].sum()
    for a, ww in zip(j, w):            # -999 means "not measured": left empty
        lines.append(f"{k},{int(higgs[a])},{ww:.4g}," + ",".join("" if v == -999 else f"{v:.4g}" for v in x[a]))
save("atlas-higgs.csv.gz", lines)
