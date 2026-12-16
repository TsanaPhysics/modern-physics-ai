# rebuilds the four data files from the public releases
#   Pantheon+SH0ES.dat        https://github.com/PantheonPlusSH0ES/DataRelease
#   firas_monopole_spec_v1.txt  https://lambda.gsfc.nasa.gov  (COBE/FIRAS)
#   desi_gaussian_bao_ALL_GCcomb_mean.txt / _cov.txt  https://github.com/CobayaSampler/bao_data
#   COM_PowerSpect_CMB-TT-binned_R3.01.txt, COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing
#       -minimum-theory_R3.01.txt       https://pla.esac.esa.int  (Planck 2018)
# usage:  python make-data.py Pantheon+SH0ES.dat firas.txt bao-mean.txt bao-cov.txt tt.txt tt-theory.txt
import sys
import numpy as np

rows = [line.split() for line in open(sys.argv[1])]
col = lambda name: np.array([float(r[rows[0].index(name)]) for r in rows[1:]])
z, mu, err = col("zHD"), col("MU_SH0ES"), col("MU_SH0ES_ERR_DIAG")
keep = (col("IS_CALIBRATOR") == 0) & (z > 0.01)   # leave out the 77 calibrators
i = np.flatnonzero(keep)[np.argsort(z[keep], kind="stable")]
np.savetxt("supernovae.csv", np.column_stack([z, mu, err])[i], fmt="%.5f,%.4f,%.4f",
           header="redshift,distance modulus,error", comments="")

f = np.loadtxt(sys.argv[2])            # 1/cm, MJy/sr, (residual), kJy/sr, (galaxy)
np.savetxt("firas.csv", f[:, [0, 1, 3]], fmt="%.2f,%.3f,%.0f",
           header="waves per cm,brightness (MJy/sr),error (kJy/sr)", comments="")

kind = {"DV_over_rs": 0, "DM_over_rs": 1, "DH_over_rs": 2}
b = [r.split() for r in open(sys.argv[3]) if r[0] != "#"]
C = np.loadtxt(sys.argv[4])
np.savetxt("bao.csv", [[float(r[0]), kind[r[2]], float(r[1]), *c] for r, c in zip(b, C)], fmt="%.6g", delimiter=",",
           header="redshift,kind (0 DV 1 DM 2 DH),distance/ruler,covariance row...", comments="")

tt, th = np.loadtxt(sys.argv[5]), np.loadtxt(sys.argv[6])
fit = np.interp(tt[:, 0], th[:, 0], th[:, 1])
np.savetxt("planck.csv", np.column_stack([tt[:, 0], tt[:, 1], tt[:, 2:4].mean(1), fit]), fmt="%.1f,%.1f,%.1f,%.1f",
           header="multipole,ripple power (uK^2),error,best theory", comments="")
