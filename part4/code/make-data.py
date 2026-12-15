# builds nuclei.csv from the AME2020 and AME2016 mass tables (measured values only)
# usage: python make-data.py mass_1.mas20.txt mass16.txt
import sys

def read(path, cols):                  # {(Z, N): binding energy per nucleon in MeV}
    out = {}
    for line in open(path).read().splitlines():
        if not line[5:15].replace(" ", "").isdigit() or not line[10:15].strip():
            continue                   # headings
        if "#" not in line[cols[0]:cols[1]]:
            N, Z = int(line[5:10]), int(line[10:15])
            out[Z, N] = float(line[cols[0]:cols[1]])/1000
    return out

new, old = read(sys.argv[1], (54, 67)), read(sys.argv[2], (54, 64))
with open("nuclei.csv", "w") as f:
    f.write("# Z,N,binding energy per nucleon (MeV),1 if absent from AME2016\n")
    for (Z, N), b in sorted(new.items()):
        f.write(f"{Z},{N},{b:.6f},{int((Z, N) not in old)}\n")
