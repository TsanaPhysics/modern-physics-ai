import torch
BINS = 64

def pattern(spacing, phase):           # chance of landing in each bin
    x = torch.arange(BINS) + 0.5
    p = 1 + torch.cos(2*torch.pi*(x[None] - phase[:, None]) / spacing[:, None])
    return p / p.sum(1, keepdim=True)

def make(n, electrons, lo=6.0, hi=12.0):   # half with fringes, half without
    wave = torch.arange(n) % 2
    spacing = lo + (hi - lo)*torch.rand(n)
    p = pattern(spacing, spacing*torch.rand(n))
    p[wave == 0] = 1 / BINS
    hits = torch.multinomial(p, electrons, replacement=True)
    counts = torch.zeros(n, BINS).scatter_add_(1, hits, torch.ones(n, electrons))
    return counts, wave
