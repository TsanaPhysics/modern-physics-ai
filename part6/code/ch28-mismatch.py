import numpy as np, torch
from runpy import run_path
g = run_path("ch28-simulate.py")       # same universes, same network
universes, train, answer, sky = (g[k] for k in (
    "universes", "train", "answer", "sky"))
z, rng = g["z"], g["rng"]

def dust(size):                        # dims the far ones
    return lambda n: size * z
def unsure(n):                         # new dust in every sky
    return rng.uniform(-0.2, 0.2, (n, 1)) * z

def odd(net, x):                       # how unlike its own skies x looks
    m = (100*answer(net, x)[0]).round()/100
    want = torch.stack([torch.tensor(g["squeeze"](
        g["curve"][int(200*v)] - g["base"])) for v in m.clamp(0, 1)])
    return ((x - want)**2 @ torch.tensor(weight)).float()
weight = np.array([(1/g["err"][i]**2).sum() for i in g["bins"]])/100

if __name__ == "__main__":
    plain = train(); wise = train(unsure)
    print("sky with          network   truth in error bar   mean miss"
          "   error bar")
    for name, trick in (("no dust", dust(0)), ("dust 0.1 z", dust(.1))):
        x, m = universes(4000, trick); m = m.clamp(0, 1)
        use = (m > .15) & (m < .5)
        for who, net in (("plain", plain), ("wise", wise)):
            a, s = answer(net, x)
            print(f"{name:18s}{who:7s}"
                  f"{100*(abs(a-m) < s)[use].float().mean():12.0f}%"
                  f"{(a-m)[use].mean():17.3f}{s[use].mean():12.3f}")
    x = {k: universes(4000, dust(k))[0] for k in (0, .1)}
    cut = odd(plain, x[0]).double().quantile(.95)
    print(f"\ndusty skies that look strange to it: "
          f"{100*(odd(plain, x[.1]) > cut).float().mean():.0f}%"
          f" (clean ones: 5%)")
    for who, net in (("plain", plain), ("wise", wise)):
        a, s = answer(net, sky)
        print(f"real sky, {who:5s}  matter {a[0]:.2f} +- {s[0]:.2f}")
