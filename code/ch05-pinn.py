# physics in the loss: dN/dt = -N/(gamma*tau), data only at early times
import math, torch
from torch import nn
from torch.autograd import grad
torch.set_default_dtype(torch.float64)
life = 34.8                                       # gamma*tau, us
t_data = torch.tensor([[0.], [5.], [10.], [15.]])
noise = torch.tensor([[0.], [.01], [-.01], [.01]])
N_data = torch.exp(-t_data / life) + noise
t_all = torch.linspace(0, 100, 101).reshape(-1, 1)

def train(use_physics):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(1, 20), nn.Tanh(),
                        nn.Linear(20, 20), nn.Tanh(), nn.Linear(20, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    for step in range(5000):
        J = ((net(t_data / 50 - 1) - N_data)**2).mean()
        if use_physics:
            t = t_all.clone().requires_grad_(True)
            N = net(t / 50 - 1)
            dN = grad(N.sum(), t, create_graph=True)[0]
            J = J + ((life * dN + N)**2).mean()
        opt.zero_grad(); J.backward(); opt.step()
    return net

plain, physics = train(False), train(True)
print("t (us)  true   data only  data+physics")
for s in (10, 40, 70, 100):
    t = torch.tensor([[s / 50 - 1.0]])
    print(f"{s:5d} {math.exp(-s / life):6.3f} "
          f"{plain(t).item():9.3f} {physics(t).item():12.3f}")
