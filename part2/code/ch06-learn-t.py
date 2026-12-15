import torch
torch.manual_seed(6)
C2 = 14.388                            # hc/k in (micrometre)(1000 K)

def log_planck(lam, t): return -5*lam.log() - torch.log(torch.exp(C2/(lam*t)) - 1)
def log_wien(lam, t):   return -5*lam.log() - C2/(lam*t)
def log_rj(lam, t):     return -4*lam.log() + torch.log(t/C2)

t_true = torch.tensor(1.973)           # furnace at 1700 C, in units of 1000 K
train = torch.linspace(0.8, 2.0, 25)   # micrometre
test = torch.linspace(4.0, 12.0, 17)
noisy = lambda lam: log_planck(lam, t_true) + 0.02*torch.randn(len(lam))
y_train, y_test = noisy(train), noisy(test)

results = {}
print("model       T (K)   train     test")
laws = {"Rayleigh": log_rj, "Wien": log_wien, "Planck": log_planck}
for name, law in laws.items():
    w = torch.tensor([1.0, 0.0], requires_grad=True)  # T, size
    opt = torch.optim.Adam([w], lr=0.02)
    for step in range(6000):
        J = ((law(train, w[0].abs()) + w[1] - y_train)**2).mean()
        opt.zero_grad(); J.backward(); opt.step()
    w = w.detach(); w[0] = w[0].abs()
    rms = lambda lam, y: ((law(lam, w[0]) + w[1] - y)**2).mean().sqrt().item()
    results[name] = w
    print(f"{name:9s}{1000*w[0]:8.0f}{rms(train, y_train):8.3f}{rms(test, y_test):9.3f}")
