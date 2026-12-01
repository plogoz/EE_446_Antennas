import numpy as np

ETA = 120 * np.pi  # free-space impedance [ohm]


# ---------- Analysis: simple Hammerstad model (eqs. 2.116-2.117) ----------

def eps_re_2_117(W, h, eps_r):
    """Effective dielectric constant, eq. (2.117)."""
    u = W / h
    F = (1 + 12 / u)**-0.5 + 0.04 * (1 - u)**2 if u <= 1 else (1 + 12 / u)**-0.5
    return 0.5 * (eps_r + 1) + 0.5 * (eps_r - 1) * F


def z0m_2_116(W, h, eps_r):
    """Characteristic impedance, eqs. (2.116a/b). Max error < 1%."""
    u = W / h
    ere = eps_re_2_117(W, h, eps_r)
    if u <= 1:
        return ETA / (2 * np.pi * np.sqrt(ere)) * np.log(8 / u + 0.25 * u)
    return ETA / np.sqrt(ere) / (u + 1.393 + 0.667 * np.log(u + 1.444))


# ---------- Analysis: Hammerstad-Jensen model (eqs. 2.119-2.123) ----------

def z0m_hj(W, h, eps_r):
    """Accurate model: Z0m < 0.2% error for eps_r <= 128, 0.01 <= W/h <= 100."""
    u = W / h

    # eq. (2.120)
    f_u = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u)**0.7528)
    # eq. (2.119): impedance with eps_r = 1, t = 0
    z0a = ETA / (2 * np.pi) * np.log(f_u / u + np.sqrt(1 + (2 / u)**2))

    # eqs. (2.121, 2.122a/b)
    a_u = (1 + (1 / 49) * np.log((u**4 + (u / 52)**2) / (u**4 + 0.432))
           + (1 / 18.7) * np.log(1 + (u / 18.1)**3))
    b_e = 0.564 * ((eps_r - 0.9) / (eps_r + 3))**0.053
    ere = 0.5 * (eps_r + 1) + 0.5 * (eps_r - 1) * (1 + 10 / u)**(-a_u * b_e)

    return z0a / np.sqrt(ere), ere  # eq. (2.123)


# ---------- Synthesis: W/h from target Z0m (eq. 2.118) ----------

def w_from_z0m(Z0m, h, eps_r):
    """Strip width for a target impedance, eqs. (2.118a/b). Accuracy < 1%."""
    A = (Z0m / 60) * np.sqrt((eps_r + 1) / 2) \
        + ((eps_r - 1) / (eps_r + 1)) * (0.23 + 0.11 / eps_r)
    if A > 1.52:  # narrow strip (Z0m*sqrt(eps_re) > 89.91)
        wb = 8 * np.exp(A) / (np.exp(2 * A) - 2)
    else:
        B = 60 * np.pi**2 / (Z0m * np.sqrt(eps_r))
        wb = (2 / np.pi) * (B - 1 - np.log(2 * B - 1)
             + ((eps_r - 1) / (2 * eps_r))
               * (np.log(B - 1) + 0.39 - 0.61 / eps_r))
    return wb * h


# ---------- Optional: finite strip thickness correction (eqs. 2.124-2.127) ----------

def z0m_finite_t(W, h, t, eps_r):
    """Impedance with finite metal thickness t, eqs. (2.124-2.127)."""
    wb = W / h
    if wb <= 1 / (2 * np.pi):
        we_b = wb + (1.25 / np.pi) * (t / h) * (1 + np.log(4 * np.pi * W / t))
    else:
        we_b = wb + (1.25 / np.pi) * (t / h) * (1 + np.log(2 * h / t))

    F = (1 + 12 / wb)**-0.5 + 0.04 * (1 - wb)**2 if wb <= 1 else (1 + 12 / wb)**-0.5
    C = (eps_r - 1) / 4.6 * (t / h) / np.sqrt(wb)
    ere = 0.5 * (eps_r + 1) + 0.5 * (eps_r - 1) * F - C

    if wb <= 1:
        z0 = ETA / (2 * np.pi * np.sqrt(ere)) * np.log(8 / we_b + 0.25 * we_b)
    else:
        z0 = ETA / np.sqrt(ere) / (we_b + 1.393 + 0.667 * np.log(we_b + 1.444))
    return z0, ere
