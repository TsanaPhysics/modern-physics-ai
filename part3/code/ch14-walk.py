import torch
torch.manual_seed(14)

def log_psi(r, a):                     # guess for hydrogen: exp(-a r)
    return -a*r.norm(dim=1)

def local_energy(r, a):                # H psi / psi, in units of 27.2 eV
    d = r.norm(dim=1)
    return -a**2/2 + a/d - 1/d

print("  a    energy (eV)   spread (eV)")
for a in (0.6, 0.8, 1.0, 1.2):
    r, seen = torch.randn(4000, 3), []
    for step in range(600):            # wander, guided by psi^2
        new = r + 0.6*torch.randn_like(r)
        odds = torch.exp(2*(log_psi(new, a) - log_psi(r, a)))
        go = torch.rand(4000) < odds
        r[go] = new[go]
        if step >= 200: seen.append(local_energy(r, a))
    E = 27.211*torch.cat(seen)
    print(f"{a:4.1f}{E.mean():12.2f}{E.std():13.2f}")
