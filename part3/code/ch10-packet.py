import numpy as np
hbar = 0.1158                          # in units of m_e nm^2 / fs
N, box = 1024, 40.0                    # grid points, nanometres
x = np.linspace(-box/2, box/2, N, endpoint=False)
k = 2*np.pi*np.fft.fftfreq(N, box/N)

psi = np.exp(-x**2/(4*0.5**2) + 0j)    # width 0.5 nm, at rest
psi /= np.sqrt((abs(psi)**2).sum()*box/N)
step = np.exp(-1j*hbar*k**2/2*1.0)     # one femtosecond

print("t (fs)  width (nm)  inside +-1 nm   total")
for t in range(0, 21):
    P = abs(psi)**2*box/N
    if t % 5 == 0:
        width = np.sqrt((P*x**2).sum())
        near = P[abs(x) < 1].sum()
        print(f"{t:4d}{width:11.2f}{100*near:14.1f}%{P.sum():11.3f}")
    psi = np.fft.ifft(step*np.fft.fft(psi))
