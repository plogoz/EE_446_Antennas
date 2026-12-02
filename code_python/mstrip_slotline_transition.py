# %% 1
import numpy as np

from microstrip_design import eps_re_2_117, z0m_2_116
from slot_line_design import slotline_lambda_s, slotline_z0s

# %% 2
# all units are SI units
fmin = 2e9
fmax = 7e9
f0s = np.sqrt(fmin * fmax)   # slotline design frequency (geometric mean of the band)
f0m = np.sqrt(fmin * fmax)   # microstrip design frequency
epsr = 4.4
c = 3e8
h = 8e-4

Ws = 4e-4   # slotline width
Wm = 5e-4   # microstrip width

# %% 3
# slotline parameters at f0s
Z0s = slotline_z0s(Ws, h, epsr, f0s)
lambda_s = slotline_lambda_s(Ws, h, epsr, f0s)
beta_s = 2 * np.pi / lambda_s

# microstrip parameters at f0m
Z0m = z0m_2_116(Wm, h, epsr)
lambda_m = c / f0m / np.sqrt(eps_re_2_117(Wm, h, epsr))
beta_m = 2 * np.pi / lambda_m

# %% 4
# transmission lines
def Z_open_circuit(z0, beta, l) :
    "Equivalent open-circuit impedance"
    return 1j * z0 / np.tan(beta * l)

def Z_short_circuit(z0, beta, l) :
    "Equivalent short-circuit impedance"
    return 1j * z0 * np.tan(beta * l)

# transformer model param.
def n(f0, lambda_s, h, epsr) :
    "Transformer turns ratio, eqs. (5.64)-(5.66)"
    lambda0 = c / f0
    u = np.sqrt(epsr - (lambda0 / lambda_s)**2.)
    v = np.sqrt((lambda0 / lambda_s)**2 - 1.)
    q0 = 2 * np.pi * u / lambda0 * h + np.arctan(u / v)
    return np.cos(2 * np.pi * u / lambda0 * h) - 1 / np.tan(q0) * np.sin(2 * np.pi * u / lambda0 * h)

# %% 5
# equivalent circuit of the transition, seen from the microstrip side (eqs. 5.57-5.61)
def X_s(z0s, theta_s, Lsc, f0) :
    "Input reactance of the extended slotline, eq. (5.57). Lsc = inductance of the shorted slot end"
    if Lsc == 0.0 :   # ideal short at the end
        return z0s * np.tan(theta_s)
    w = 2 * np.pi * f0
    return z0s * (w * Lsc + z0s * np.tan(theta_s)) / (z0s - w * Lsc * np.tan(theta_s))

def X_m(z0m, theta_m, Coc, f0) :
    "Input reactance of the extended microstrip, eq. (5.58). Coc = capacitance of the open microstrip end"
    if Coc == 0.0 :   # ideal open at the end
        return -z0m / np.tan(theta_m)
    w = 2 * np.pi * f0
    return z0m * (z0m * np.tan(theta_m) - 1 / (w * Coc)) / (z0m + np.tan(theta_m) / (w * Coc))

def r_transformed(n, z0s, xs) :
    "Resistance after the ideal transformer, eq. (5.59)"
    return n**2 * z0s * xs**2 / (z0s**2 + xs**2)

def x_transformed(n, z0s, xs) :
    "Reactance after the ideal transformer, eq. (5.60)"
    return n**2 * z0s**2 * xs / (z0s**2 + xs**2)

def gamma(r, xm, x, z0m) :
    "Input reflection coefficient of the transition, eq. (5.61)"
    return (r - z0m + 1j * (xm + x)) / (r + z0m + 1j * (xm + x))

# %% 6
# stub lengths: the extended microstrip looks like a short circuit at f0,
# the extended slotline looks like an open circuit at f0
def l_slot_stub(z0s, lambda_s, f0, Lsc = 0.) :
    "Slotline extension length, open circuit at f0 (thesis eqs. 4-10, 4-11)"
    if Lsc == 0. :
        return lambda_s / 4
    return lambda_s / (2 * np.pi) * np.arctan(z0s / (2 * np.pi * f0 * Lsc))

def l_mstrip_stub(z0m, lambda_m, f0, Coc = 0.) :
    "Microstrip extension length, short circuit at f0 (thesis eqs. 4-10, 4-11)"
    if Coc == 0. :
        return lambda_m / 4
    return lambda_m / (2 * np.pi) * np.arctan(1 / (2 * np.pi * f0 * z0m * Coc))

# %% 7
print(Z0s, lambda_s, n(f0s, lambda_s, h, epsr))
print(l_slot_stub(Z0s, lambda_s, f0s), l_mstrip_stub(Z0m, lambda_m, f0m))

# %% 8
# wide band: each stub is dimensioned at its own resonant frequency, so the two
# stubs do not have to be resonant at the same frequency (or the same wavelength)
def stub_lengths(f_rs, f_rm) :
    "Stub lengths from their resonant frequencies: slot open at f_rs, microstrip short at f_rm"
    l_s = l_slot_stub(slotline_z0s(Ws, h, epsr, f_rs),
                      slotline_lambda_s(Ws, h, epsr, f_rs), f_rs) if f_rs else 0.
    l_m = l_mstrip_stub(Z0m, c / f_rm / np.sqrt(eps_re_2_117(Wm, h, epsr)), f_rm) if f_rm else 0.
    return l_s, l_m

# line parameters across the band: Z0s, lambda_s and n vary with frequency,
# Z0m and lambda_m are quasi-static (no dispersion)
def band_lines(f_band) :
    "Frequency-dependent line parameters, computed once for a band sweep"
    z0s = np.array([slotline_z0s(Ws, h, epsr, f, check = False) for f in f_band])
    lambda_s = np.array([slotline_lambda_s(Ws, h, epsr, f, check = False) for f in f_band])
    n_f = np.array([n(f, ls, h, epsr) for f, ls in zip(f_band, lambda_s)])
    return z0s, lambda_s, n_f

def gamma_band(l_s, l_m, f_band, lines) :
    "Reflection coefficient of the transition over the band f_band (Z0m seen at the junction)"
    z0s, lambda_s, n_f = lines
    lambda_m = c / f_band / np.sqrt(eps_re_2_117(Wm, h, epsr))
    theta_s = 2 * np.pi * l_s / lambda_s
    theta_m = 2 * np.pi * l_m / lambda_m
    xs = X_s(z0s, theta_s, 0., f_band)
    xm = X_m(Z0m, theta_m, 0., f_band)
    r = r_transformed(n_f, z0s, xs)
    x = x_transformed(n_f, z0s, xs)
    return (r - Z0m + 1j * (xm + x)) / (r + Z0m + 1j * (xm + x))

# %% 9
# tuning: pick the two stub resonances that flatten |Gamma| over the band
def tune_stubs(f_band, n_steps = 25) :
    "Grid search of (f_rs, f_rm) minimizing the worst |Gamma| in band"
    f0 = np.sqrt(f_band[0] * f_band[-1])
    lines = band_lines(f_band)
    ratios = np.linspace(0.7, 1.5, n_steps)
    best = None
    for rs in ratios :
        for rm in ratios :
            l_s, l_m = stub_lengths(f0 * rs, f0 * rm)
            g = np.abs(gamma_band(l_s, l_m, f_band, lines))
            if best is None or g.max() < best[0] :
                best = (g.max(), f0 * rs, f0 * rm, l_s, l_m)
    return best

# %% 10
# example on the 2-7 GHz band: classic design (both stubs at f0s) vs tuned stubs
f_band = np.linspace(fmin, fmax, 101)
lines = band_lines(f_band)

l_s0, l_m0 = stub_lengths(f0s, f0s)
g0 = np.abs(gamma_band(l_s0, l_m0, f_band, lines))

worst, f_rs, f_rm, l_s, l_m = tune_stubs(f_band)
g1 = np.abs(gamma_band(l_s, l_m, f_band, lines))

print(f"classic : l_s = {l_s0*1e3:7.3f} mm  l_m = {l_m0*1e3:7.3f} mm  "
      f"worst |Gamma| = {g0.max():.4f}  RL = {-20*np.log10(g0.max()):.1f} dB")
print(f"tuned   : l_s = {l_s*1e3:7.3f} mm  l_m = {l_m*1e3:7.3f} mm  "
      f"f_rs = {f_rs*1e-9:.2f} GHz  f_rm = {f_rm*1e-9:.2f} GHz")
print(f"tuned   : worst |Gamma| = {worst:.4f}  RL = {-20*np.log10(worst):.1f} dB  "
      f"worst transmission = {1 - worst**2:.4f}  worst VSWR = {(1+worst)/(1-worst):.3f}")