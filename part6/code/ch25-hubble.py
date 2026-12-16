import numpy as np
c = 299792.458                         # km/s
# Hubble 1929, table 1: distance (Mpc) and speed (km/s) of 24 nebulae
far = np.array([.032, .034, .214, .263, .275, .275, .45, .5, .5, .63, .8,
                .9, .9, .9, .9, 1, 1.1, 1.1, 1.4, 1.7, 2, 2, 2, 2])
speed = np.array([170, 290, -130, -70, -185, -220, 200, 290, 270, 200, 300,
                  -30, 650, 150, 500, 920, 450, 500, 500, 960, 500, 850,
                  800, 1090])
# supernovae: redshift, distance modulus, error
z, mu, err = np.loadtxt("supernovae.csv", delimiter=",", skiprows=1).T
d = 10**(mu/5 - 5)                     # distance in Mpc

def slope(d, v, w=1):                  # best line through the origin
    return (w*d*v).sum() / (w*d*d).sum()

def age(H):                            # 1/H in billions of years
    return 977.8 / H

if __name__ == "__main__":
    near = (z > 0.023) & (z < 0.08)
    w = 1 / (d*err*np.log(10)/5)[near]**2
    for name, H in (("Hubble 1929, 24 nebulae", slope(far, speed)),
                    (f"supernovae, {near.sum()} of them",
                     slope(d[near], c*z[near], w))):
        print(f"{name:28s} H = {H:5.1f} km/s/Mpc   1/H = {age(H):4.1f} Gyr")
