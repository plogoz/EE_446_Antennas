# %% 1
from jedi.third_party.typeshed.stubs.tensorflow.tensorflow import zeros
import numpy as np

C0 = 299_792_458.0  # speed of light [m/s]


def _check(name, value, lo, hi):
    if not (lo <= value <= hi):
        print(f"Warning: eq. {name} used outside validity range "
              f"({value:.4g} not in [{lo}, {hi}])")

def z0s_eq_5_41(W, h, eps_r, f0, check=True):
    """Z0s for 0.0015 <= W/lambda0 <= 0.075 and 2.22 <= eps_r <= 3.8."""
    lam0 = C0 / f0
    Wl, Wh, hl = W / lam0, W / h, h / lam0
    if check:
        _check("(5.41) W/lambda0", Wl, 0.0015, 0.075)
        _check("(5.41) eps_r", eps_r, 2.22, 3.8)
    ln = np.log
    return (60 + 3.69 * np.sin((eps_r - 2.22) * np.pi / 2.36)
            + 133.5 * ln(10 * eps_r) * np.sqrt(Wl)
            + 2.81 * (1 - 0.011 * eps_r * (4.48 - ln(eps_r))) * Wh * ln(100 * hl)
            + 131.1 * (1.028 - ln(eps_r)) * np.sqrt(hl)
            + 12.48 * (1 + 0.18 * ln(eps_r))
              * Wh / np.sqrt(eps_r - 2.06 + 0.85 * Wh**2))


def z0s_eq_5_43(W, b, eps_r, f0, check=True):
    """Z0s for 0.0015 <= W/lambda0 <= 0.075 and 3.8 <= eps_r <= 9.8."""
    lam0 = C0 / f0
    Wl, Wb, bl = W / lam0, W / b, b / lam0
    if check:
        _check("(5.43) W/lambda0", Wl, 0.0015, 0.075)
        _check("(5.43) eps_r", eps_r, 3.8, 9.8)
    return (73.6 - 2.15 * eps_r
            + (638.9 - 31.37 * eps_r) * Wl**0.6
            + (36.23 * np.sqrt(eps_r**2 + 41) - 225)
              * Wb / (Wb + 0.876 * eps_r - 2)
            + 0.51 * (eps_r + 2.12) * Wb * np.log(100 * bl)
            - 0.753 * eps_r * bl / np.sqrt(Wl))


def z0s_eq_5_45(W, b, eps_r, f0, check=True):
    """Z0s for 0.075 <= W/lambda0 <= 1.0 and 2.22 <= eps_r <= 3.8."""
    lam0 = C0 / f0
    Wl, Wb, bl = W / lam0, W / b, b / lam0
    if check:
        _check("(5.45) W/lambda0", Wl, 0.075, 1.0)
        _check("(5.45) eps_r", eps_r, 2.22, 3.8)
    inner = (Wb + 2.32 * eps_r - 0.56) * ((32.5 - 6.67 * eps_r)
                                           * (100 * bl)**2 - 1)
    return (133 + 10.34 * (eps_r - 1.8)**2
            + 2.87 * (2.96 + (eps_r - 1.582)**2) * np.sqrt(inner)
            - 684.45 * bl * (eps_r + 1.35)**2
            + 13.23 * ((eps_r - 1.722) * Wl)**2)


def z0s_eq_5_47(W, h, eps_r, f0, check=True):
    """Z0s for 0.075 <= W/lambda0 <= 1.0 and 3.8 <= eps_r <= 9.8.
    atan takes its principal value."""
    lam0 = C0 / f0
    Wl, Wh, hl = W / lam0, W / h, 100 * h / lam0
    if check:
        _check("(5.47) W/lambda0", W / lam0, 0.075, 1.0)
        _check("(5.47) eps_r", eps_r, 3.8, 9.8)
    expo = 1.11 + 0.132 * (eps_r - 27.7) / (hl + 5)
    return (120.75 - 3.74 * eps_r
            + 50 * (np.arctan(2 * eps_r) - 0.8) * Wh**expo
              * np.log(hl + np.sqrt(hl**2 + 1))
            + 14.21 * (1 - 0.458 * eps_r)
              * (hl + 5.1 * np.log(eps_r) - 13.1) * (Wl + 0.33)**2)


def slotline_z0s(W, h, eps_r, f0, check=True):
    """Automatic selection of the valid Garg/Bahl Z0s equation."""
    lam0 = C0 / f0
    wide = W / lam0 > 0.075
    low_eps = eps_r <= 3.8
    if not wide and low_eps:
        return z0s_eq_5_41(W, h, eps_r, f0, check)
    elif not wide:
        return z0s_eq_5_43(W, h, eps_r, f0, check)
    elif low_eps:
        return z0s_eq_5_45(W, h, eps_r, f0, check)
    else:
        return z0s_eq_5_47(W, h, eps_r, f0, check)

# %% 2
Ws = 4e-4
h = 8e-4
epsr = 4.4
f0 = 3.74e9

z0s = slotline_z0s(Ws, h, epsr, f0)
print(z0s)
# %% 3

Ws = np.linspace(1e-4, 8e-4, 15)
z0s = np.zeros_like(Ws);

for i in range(len(Ws)) :
    z0s[i] = slotline_z0s(Ws[i], h, epsr, f0)
print(z0s)
