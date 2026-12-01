# %% 1
import numpy as np

# %% 2

# all units are SI units
f0s = np.sqrt(2e9 * 7e9)
f0m = np.sqrt(2e9 * 7e9)
epsr = 4.4
c = 3e8
h = 8e-4

# Ws =
Wm = 5e-4

# %% 3

beta_s = 2 * np.pi * f0s / c
beta_m = 2 * np.pi * f0m / c

omega_s = 2 * np.pi * f0s
omega_m = 2 * np.pi * f0m

# transmission lines
def Z_open_circuit(z0, beta, l) :
    "Equivalent open-circuit impedance"
    return 1j * z0 / np.tan(beta * l)

def Z_short_circuit(z0, beta, l) :
    "Equivalent short-circuit impedance"
    return 1j * z0 * np.tan(beta * l)

# transformer model param.
def n(f0, lambda_s, h, epsr) :
    "transformer turn ratio"
    lambda0 = c / f0
    u = np.sqrt(epsr - np.pow(lambda0 / lambda_s, 2.))
    v = np.sqrt(np.pow(lambda0 / lambda_s, 2) - 1.)
    q0 = (2 * np.pi * u) / lambda0 * h + np.arctan(u / v)
    return np.cos( 2 * np.pi * u / lambda0 * h) - 1 / np.tan(q0) * np.sin(2 * np.pi * u / lambda0 * h)

# def optimal_len(Zos, Zom, f0s, f0m, Lsc, Coc, lambda_s, lambda_m):
#     "Pas très utile apparement"
#     ls = lambda_s / ( 2 * np.pi) * np.arctan( Zos / ( 2 * np.pi * f0s * Lsc))
#     lm ) lambda_m / (2 * np.pi) * np.arctan(1 / (2 * np.pi * f0m * Zom * Coc))
#     return (ls, lm)

# %% 4
print(n(3.74e9, 4.88e-2, h, epsr))
