def slide(signal, kernel):             # the whole idea of convolution
    n = len(kernel)
    return [sum(k*s for k, s in zip(kernel, signal[i:i+n]))
            for i in range(len(signal) - n + 1)]

kernel = [1, 0, -1, 0, 1]              # looks for crests 4 bins apart
fringes = [2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1]
shifted = fringes[2:] + [2, 1]
flat = [1]*12
for name, s in (("fringes", fringes), ("shifted", shifted), ("flat", flat)):
    out = slide(s, kernel)
    print(f"{name:8s}", out, " max", max(out))
