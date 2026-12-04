# %% 1
# Sizing of the microstrip -> slotline feed of the Vivaldi antenna.
# Everything is computed from the inputs of cell 2, with the functions of the other modules of this folder.
# The Chebyshev target ZT is NOT forced to n^2 * Z0s: leave ZT = None for the classic value, or set it to tune.
# All units are SI (the summary is printed in mm).
import contextlib
import io
import os
import sys

import numpy as np

# the folder of this script must be on the path, also when it is run with runpy from the repo root
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

with contextlib.redirect_stdout(io.StringIO()):   # these modules run their examples on import
    import calcul
    import microstrip_design
    import mstrip_slotline_transition as transition
    import slot_line_design

C0 = 299_792_458.0  # speed of light [m/s]

# %% 2
# ---------- Inputs ----------
fmin = 2e9                    # lower edge of the band
fmax = 7e9                    # upper edge of the band
f0s = np.sqrt(fmin * fmax) - 1.5e9    # slotline design frequency (Z0s, lambda_s, n, cavity)
f0m = (fmin + fmax) / 2      # microstrip design frequency (Chebyshev centre, lambda_m, stub)
eps_r = 4.4                   # substrate permittivity
h = 0.8e-3                    # substrate thickness
Ws = 4e-4                   # slotline width
Z0 = 50.0                     # source (connector) impedance
Gamma_max = 0.01              # maximum in-band reflection of the Chebyshev transformer
ZT = None                     # Chebyshev target impedance. None = n^2 * Z0s (classic match), or a value in ohm

# %% 3
# ---------- Sizing ----------
def size(f0s, f0m, fmin, eps_r, h, Ws, Z0=50.0, Gamma_max=0.01, ZT=None):
    "All dimensions of the feed, returned in a dict (SI units)"
    # slotline at f0s (Janaswamy & Schaubert, eqs. 5.40-5.47) and transformer ratio n (eqs. 5.64-5.66)
    lam0s = C0 / f0s
    Z0s = slot_line_design.slotline_z0s(Ws, h, eps_r, f0s)
    lam_s = slot_line_design.slotline_lambda_s(Ws, h, eps_r, f0s)
    eps_re_s = slot_line_design.slotline_eps_re(Ws, h, eps_r, f0s, check=False)
    n = calcul.calculn(eps_r, h, lam0s, lam_s)
    Z_n2 = n**2 * Z0s                       # resistance seen by the microstrip at the junction (ideal stubs)
    ZT = Z_n2 if ZT is None else ZT

    # Chebyshev transformer Z0 -> ZT, centred at f0m: theta = pi/2 at f0m, theta_m at fmin
    theta_m = np.pi / 2 * fmin / f0m
    with contextlib.redirect_stdout(io.StringIO()):   # calculN prints when no transformer is needed
        N = calcul.calculN(Gamma_max, ZT, Z0, theta_m)
    Zn = calcul.calculZn(Z0, ZT, N, theta_m) if N > 0 else []
    ripple = abs(0.5 * np.log(ZT / Z0)) / calcul.chebyshevT(N, 1 / np.cos(theta_m))

    # microstrip sections: widths from eq. (2.118), eps_eff from eq. (2.117), lambda_m / 4 long at f0m
    W50 = microstrip_design.w_from_z0m(Z0, h, eps_r)
    Wn = [microstrip_design.w_from_z0m(Z, h, eps_r) for Z in Zn]
    eeff_n = [microstrip_design.eps_re_2_117(W, h, eps_r) for W in Wn]
    Ln = [C0 / f0m / (4 * np.sqrt(e)) for e in eeff_n]

    # strip crossing the slot: last Chebyshev section (the 50-ohm line if no transformer is needed)
    Z0m = Zn[-1] if N > 0 else Z0
    Wm = Wn[-1] if N > 0 else W50
    eeff_m = microstrip_design.eps_re_2_117(Wm, h, eps_r)
    lam_m = C0 / f0m / np.sqrt(eeff_m)

    # reflection at the junction with ideal stubs, eq. (5.61) with xs -> infinity, xm = 0
    gamma_junction = transition.gamma(Z_n2, 0., 0., Z0m)

    # ideal quarter-wave stubs: slot open at f0s, microstrip short at f0m
    l_s = transition.l_slot_stub(Z0s, lam_s, f0s)
    l_m = transition.l_mstrip_stub(Z0m, lam_m, f0m)

    return dict(
        # inputs
        f0s=f0s, f0m=f0m, fmin=fmin, eps_r=eps_r, h=h, Ws=Ws, Z0=Z0, Gamma_max=Gamma_max,
        # slotline
        lam0s=lam0s, Z0s=Z0s, lam_s=lam_s, eps_re_s=eps_re_s, n=n, Z_n2=Z_n2,
        # Chebyshev transformer
        ZT=ZT, theta_m=theta_m, N=N, ripple=ripple, f_pass=(fmin, 2 * f0m - fmin),
        Zn=list(Zn), Wn=Wn, eeff_n=eeff_n, Ln=Ln, W50=W50,
        # strip crossing the slot
        Z0m=Z0m, Wm=Wm, eeff_m=eeff_m, lam_m=lam_m, gamma_junction=gamma_junction,
        # stubs and cavity
        l_s=l_s, l_m=l_m, R_stub=lam_m / 4, R_cav=lam_s / 4, D_cav=lam_s / 2,
    )

# %% 4
# ---------- Summary ----------
def print_summary(r):
    "Prints the dict of size() (lengths in mm)"
    mm = 1e3
    print("=== Inputs ===")
    print(f"f0s = {r['f0s']*1e-9:.3f} GHz   f0m = {r['f0m']*1e-9:.3f} GHz   fmin = {r['fmin']*1e-9:.3f} GHz")
    print(f"eps_r = {r['eps_r']}   h = {r['h']*mm:.3f} mm   Ws = {r['Ws']*mm:.3f} mm   "
          f"Z0 = {r['Z0']:.1f} ohm   Gamma_max = {r['Gamma_max']}")

    print("\n=== Slotline @ f0s ===")
    print(f"Z0s = {r['Z0s']:.2f} ohm   lambda_s = {r['lam_s']*mm:.3f} mm   eps_re_s = {r['eps_re_s']:.3f}   "
          f"Ws/lambda0 = {r['Ws']/r['lam0s']:.4f}")
    print(f"n = {r['n']:.4f}   n^2 Z0s = {r['Z_n2']:.2f} ohm")

    print("\n=== Chebyshev transformer @ f0m ===")
    print(f"ZT = {r['ZT']:.2f} ohm   N = {r['N']}   ripple Gamma_m = {r['ripple']:.4f}   "
          f"passband = {r['f_pass'][0]*1e-9:.2f} - {r['f_pass'][1]*1e-9:.2f} GHz")
    print(f"50-ohm feed line: W = {r['W50']*mm:.4f} mm")
    print(f"{'k':>3} {'Z [ohm]':>9} {'W [mm]':>9} {'eps_eff':>8} {'L [mm]':>9}")
    for k, (Z, W, e, L) in enumerate(zip(r['Zn'], r['Wn'], r['eeff_n'], r['Ln']), start=1):
        print(f"{k:>3} {Z:>9.3f} {W*mm:>9.4f} {e:>8.4f} {L*mm:>9.4f}")

    print("\n=== Strip crossing the slot ===")
    print(f"Z0m = {r['Z0m']:.2f} ohm   Wm = {r['Wm']*mm:.4f} mm   eps_eff = {r['eeff_m']:.4f}   "
          f"lambda_m = {r['lam_m']*mm:.3f} mm")
    g = r['gamma_junction']
    print(f"junction Gamma (ideal stubs) = {abs(g):.4f}  ({20*np.log10(max(abs(g), 1e-12)):.1f} dB)")

    print("\n=== Stubs and cavity ===")
    print(f"straight slot stub l_s = {r['l_s']*mm:.3f} mm   straight microstrip stub l_m = {r['l_m']*mm:.3f} mm")
    print( f"cavity radius = {r['R_cav']*mm:.3f} mm (diameter {r['D_cav']*mm:.3f} mm)   "
        f"radial stub radius = {r['R_stub']*mm:.3f} mm")

# %% 5
# ---------- Run ----------
res = size(f0s, f0m, fmin, eps_r, h, Ws, Z0, Gamma_max, ZT)
print_summary(res)

# same names as calcul.py, so feed_compare_hfss.py can load this file instead (runpy.run_path)
er = eps_r
Wsl = Ws
lamda0s = res["lam0s"]
Lamdas = res["lam_s"]
lamdam = res["lam_m"]
Wn = res["Wn"]
Ln = res["Ln"]

def CalculWms(er, Zom, h):
    "Microstrip width for Zom, eq. (2.118), with the signature of calcul.CalculWms"
    return microstrip_design.w_from_z0m(Zom, h, er)

def calculZos(er, Wsl, lamda0s, h):
    "Slotline impedance, with the signature of calcul.calculZos"
    return slot_line_design.slotline_z0s(Wsl, h, er, C0 / lamda0s)
