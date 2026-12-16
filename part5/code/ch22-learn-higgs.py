import numpy as np, torch
from torch import nn
torch.manual_seed(22)
D = np.genfromtxt("atlas-higgs.csv.gz", delimiter=",",
                  filling_values=-1)   # simulated by ATLAS
test, higgs, weight = D[:, 0] == 1, D[:, 1] == 1, D[:, 2]
x = np.log(D[:, 3:] + 2)               # 12 measured quantities
x = (x - x[~test].mean(0))/x[~test].std(0)
X, Y = torch.tensor(x).float(), torch.tensor(higgs).float()

net = nn.Sequential(nn.Linear(12, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.002)
plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2500)
train = torch.tensor(np.flatnonzero(~test))
for step in range(2500):
    i = train[torch.randint(len(train), (1024,))]
    J = nn.functional.binary_cross_entropy_with_logits(
        net(X[i])[:, 0], Y[i])
    opt.zero_grad(); J.backward(); opt.step(); plan.step()
with torch.no_grad():
    score = torch.sigmoid(net(X))[:, 0].numpy()

def row(cut):                          # expected in all 2012 data
    keep = test & (score >= cut)
    s, b = weight[keep & higgs].sum(), weight[keep & ~higgs].sum()
    return s, b, s/b**0.5, s/(b + (0.05*b)**2)**0.5

if __name__ == "__main__":
    print("keep      Higgs  others  s/sqrt(b)  if b is 5% unsure")
    for cut in (0, 0.5, 0.8, 0.9, 0.95):
        s, b, z, zz = row(cut)
        print(f"> {cut:4.2f}{s:9.0f}{b:8.0f}{z:9.2f}{zz:14.2f}")
