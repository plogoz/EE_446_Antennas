# File name: vivaldi_design_figure.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg
"""
Dimensioned drawing of the final Vivaldi antenna, with the symbols of the report's parameter table.

The geometry is not copied: the design-parameter and derived-geometry part of vivaldi_final_design.py (everything above
its "HFSS model" section) is executed here, so the drawing always matches the HFSS model. No AEDT needed.

Panels: (a) top view of the whole board, (b) stepped microstrip feed, (c) slot crossing and radial stub,
(d) stack-up (not to scale). Top copper (ground, flare, edge slots) and bottom copper (feed, stub) are drawn
superimposed, as seen from the top.

Run: uv run python rewrite/vivaldi_design_figure.py  -> results/final_design/plots/Design dimensions.{png,pdf}
Set SHOW_VALUES = True to append the values (taken from vivaldi_final_design.py) to the symbols.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Patch, Polygon, Rectangle

SHOW_VALUES = False
HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "final_design" / "plots" / "Design dimensions"

# ---- geometry from the HFSS script (parameters + derived geometry only) -------------------
src = (HERE / "vivaldi_final_design.py").read_text(encoding="utf-8")
G = {"__name__": "vivaldi_geometry"}
exec(src.split("# ---- HFSS model")[0], G)
globals().update({k: v for k, v in G.items() if k.isupper() or k in ("stub", "flare_y", "xs", "ys", "k")})
L_FLARE = L_BOARD - X_THROAT
X_SLOT0 = X_CAV + D_CAV                                   # cavity edge where the uniform slotline starts
STUB_APEX = stub(X_FEED)[0]

# ---- symbols (same as the LaTeX table) -----------------------------------------------------
SYM = {
    "L_board": (r"L_{\mathrm{board}}", L_BOARD, "mm"), "W_board": (r"W_{\mathrm{board}}", W_BOARD, "mm"),
    "W_slot": (r"W_{\mathrm{slot}}", W_SLOT, "mm"), "D_cav": (r"D_{\mathrm{cav}}", D_CAV, "mm"),
    "X_cav": (r"X_{\mathrm{cav}}", X_CAV, "mm"), "L_slot": (r"L_{\mathrm{slot}}", L_SLOT, "mm"),
    "W_ap": (r"W_{\mathrm{aperture}}", W_APERTURE, "mm"), "R_taper": (r"R_{\mathrm{taper}}", R_TAPER, r"mm$^{-1}$"),
    "W_50": (r"W_{50\,\Omega}", W_MS, "mm"), "W_m": (r"W_m", W_MS_X, "mm"),
    "R_stub": (r"R_{\mathrm{stub}}", STUB_LEN, "mm"), "alpha": (r"\alpha", A_STUB, r"$^\circ$"),
    "tilt": (r"\theta_{\mathrm{tilt}}", STUB_TILT, r"$^\circ$"), "w_s": (r"w_s", SLOT_W, "mm"),
    "h": (r"h", T_SUB, "mm"), "eps": (r"\varepsilon_r", EPS_R, ""), "tand": (r"\tan\delta", TAN_D, ""),
}
for i in range(6):
    SYM[f"W_{i + 1}"] = (rf"W_{i + 1}", W_SECT[i], "mm")
    SYM[f"L_{i + 1}"] = (rf"L_{i + 1}", L_SECT[i], "mm")
for n, v in SLOT_LS.items():
    SYM[n] = (rf"l_{{s{n[-1]}}}", v, "mm")


def S(key, half=False):
    """Mathtext label of a symbol (optionally halved), with its value when SHOW_VALUES."""
    tex, val, unit = SYM[key]
    tex = tex + "/2" if half else tex
    if not SHOW_VALUES:
        return f"${tex}$"
    val = val / 2 if half else val
    return f"${tex}$ = {val:.4g}" + (f" {unit}" if unit and not unit.startswith("$") else unit)


# ---- drawing helpers ------------------------------------------------------------------------
CU_TOP, CU_BOT, FR4 = "#c8a03c", "#1e6eb4", "#dfe9d3"
DIM, FS = "#202020", 10
BOX = dict(fc="white", ec="none", pad=0.6, alpha=0.85)


def line(ax, p, q, **kw):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=DIM, lw=kw.pop("lw", 0.5), **kw)


def dim(ax, a, b, label, txt=None, rot=0, ha="center", va="center", ext=()):
    """Dimension line a <-> b, label at txt (default: middle), optional extension lines [(p, q), ...]."""
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=0.7, shrinkA=0, shrinkB=0,
                                                    mutation_scale=7))
    for p, q in ext:
        line(ax, p, q)
    txt = txt or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    ax.text(*txt, label, fontsize=FS, rotation=rot, ha=ha, va=va, bbox=BOX, zorder=10)


def leader(ax, target, txt, label, ha="center", va="center"):
    ax.annotate(label, xy=target, xytext=txt, fontsize=FS, ha=ha, va=va, bbox=BOX, zorder=10,
                arrowprops=dict(arrowstyle="-|>", color=DIM, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=7))


def draw_board(ax):
    """Substrate, top copper with its cut-outs, bottom copper on top (as seen from above)."""
    m = EDGE_MARGIN
    ax.add_patch(Rectangle((-m, -W_BOARD / 2 - m), L_BOARD + 2 * m, W_BOARD + 2 * m, fc=FR4, ec="0.4", lw=0.5))
    ax.add_patch(Rectangle((0, -W_BOARD / 2), L_BOARD, W_BOARD, fc=CU_TOP, ec="none"))
    cut = dict(fc=FR4, ec="none")
    ax.add_patch(Circle((X_CAV_C, 0), D_CAV / 2, **cut))
    ax.add_patch(Rectangle((X_CAV_C, -W_SLOT / 2), X_THROAT - X_CAV_C, W_SLOT, **cut))
    x = np.linspace(X_THROAT, L_BOARD, 400)
    y = np.array([flare_y(v) for v in x])
    ax.add_patch(Polygon(np.r_[np.c_[x, y], np.c_[x[::-1], -y[::-1]]], **cut))
    for n in SLOT_LS:
        x0 = X_THROAT + SLOT_FRAC[n] * L_FLARE - SLOT_W / 2
        ax.add_patch(Rectangle((x0, W_BOARD / 2 - SLOT_LS[n]), SLOT_W, SLOT_LS[n], **cut))
        ax.add_patch(Rectangle((x0, -W_BOARD / 2), SLOT_W, SLOT_LS[n], **cut))
    feed = dict(fc=CU_BOT, ec="none", alpha=0.85)
    ax.add_patch(Polygon(FEED, **feed))
    ax.add_patch(Polygon(stub(X_FEED), **feed))
    ax.set_aspect("equal")
    ax.axis("off")


def zoom_box(ax, xl, yl, label):
    ax.add_patch(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fc="none", ec="k", ls="--", lw=0.7))
    ax.text(xl[0] + 0.8, yl[1] - 0.8, label, fontsize=FS, ha="left", va="top", bbox=BOX)


# ---- figure -----------------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 11.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], width_ratios=[1.25, 1, 0.75], hspace=0.02, wspace=0.08)
ax_a, ax_b, ax_c, ax_d = (fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]),
                          fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]))
B_XL, B_YL = (-3, X_FEED + 17), (Y_RUN - 10, 13)
C_XL, C_YL = (X_FEED - 9, X_FEED + 12), (-7.5, 12)

# (a) top view --------------------------------------------------------------------------------
ax = ax_a
draw_board(ax)
Wb, Lb = W_BOARD / 2, L_BOARD
dim(ax, (0, -Wb - 9), (Lb, -Wb - 9), S("L_board"), txt=(Lb / 2, -Wb - 9),
    ext=[((0, -Wb - 1), (0, -Wb - 11)), ((Lb, -Wb - 1), (Lb, -Wb - 11))])
dim(ax, (Lb + 16, -Wb), (Lb + 16, Wb), S("W_board"), rot=90,
    ext=[((Lb + 1, Wb), (Lb + 18, Wb)), ((Lb + 1, -Wb), (Lb + 18, -Wb))])
Wa = W_APERTURE / 2
dim(ax, (Lb + 7, -Wa), (Lb + 7, Wa), S("W_ap"), rot=90,
    ext=[((Lb + 1, Wa), (Lb + 9, Wa)), ((Lb + 1, -Wa), (Lb + 9, -Wa))])
yc = D_CAV / 2 + 7
dim(ax, (0, yc), (X_CAV, yc), S("X_cav"), txt=(X_CAV / 2, yc + 4.5), ext=[((X_CAV, 0), (X_CAV, yc + 2))])
dim(ax, (X_CAV, yc), (X_SLOT0, yc), S("D_cav"), txt=(X_CAV_C, yc + 4.5), ext=[((X_SLOT0, 0), (X_SLOT0, yc + 2))])
for n in SLOT_LS:
    x1 = X_THROAT + SLOT_FRAC[n] * L_FLARE + SLOT_W / 2
    d = SLOT_LS[n]
    dim(ax, (x1 + 3, Wb - d), (x1 + 3, Wb), S(n), txt=(x1 + 4.5, Wb - d / 2), ha="left",
        ext=[((x1, Wb - d), (x1 + 4.5, Wb - d))])
x0 = X_THROAT + SLOT_FRAC["ls1"] * L_FLARE - SLOT_W / 2
dim(ax, (x0, Wb + 6), (x0 + SLOT_W, Wb + 6), S("w_s"), txt=(x0 + SLOT_W / 2, Wb + 10),
    ext=[((x0, Wb), (x0, Wb + 8)), ((x0 + SLOT_W, Wb), (x0 + SLOT_W, Wb + 8))])
xr = X_THROAT + 0.8 * L_FLARE
leader(ax, (xr, flare_y(xr)), (Lb - 22, 0), "exponential flare\n" + S("R_taper"))
leader(ax, (0, Y_RUN), (-12, Y_RUN - 14), r"port, 50 $\Omega$")
zoom_box(ax, B_XL, B_YL, "(b)")
zoom_box(ax, C_XL, C_YL, "(c)")
ax.set_xlim(-22, Lb + 26)
ax.set_ylim(-Wb - 17, Wb + 15)
ax.set_title("(a) top view", fontsize=FS + 2)

# (b) feed ---------------------------------------------------------------------------------------
ax = ax_b
draw_board(ax)
yd, xd = Y_RUN - 5, X_FEED + 4                       # dimension lines: below the horizontal run, right of the vertical
leader(ax, (xs[1] / 2, Y_RUN + W_MS / 2), (xs[1] / 2, Y_RUN + 6), S("W_50"))
for i in range(k + 1):                               # horizontal sections (the bend section only up to its middle)
    a, b, w = xs[i + 1], (xs[i + 2] if i < k else X_FEED), W_SECT[i]
    dim(ax, (a, yd), (b, yd), S(f"L_{i + 1}", half=i == k), txt=((a + b) / 2, yd - 2.2),
        ext=[((a, Y_RUN - w / 2), (a, yd - 1)), ((b, Y_RUN - W_SECT[k] / 2), (b, yd - 1))])
    leader(ax, ((a + b) / 2, Y_RUN + w / 2), ((a + b) / 2, Y_RUN + 6), S(f"W_{i + 1}"))
for i in range(k, len(L_SECT)):                      # vertical sections (the bend section from its middle)
    a, b, w = ys[i - k], ys[i - k + 1], W_SECT[i]
    dim(ax, (xd, a), (xd, b), S(f"L_{i + 1}", half=i == k), txt=(xd + 1.2, (a + b) / 2), ha="left",
        ext=[((X_FEED + w / 2, a), (xd + 1, a)), ((X_FEED + w / 2, b), (xd + 1, b))])
    if i > k:
        leader(ax, (X_FEED - w / 2, (a + b) / 2), (X_FEED - 6, (a + b) / 2), S(f"W_{i + 1}"), ha="right")
ax.text(X_FEED + 9, 3, "see (c)", fontsize=FS - 1, style="italic")
ax.set_xlim(*B_XL)
ax.set_ylim(*B_YL)
ax.set_title("(b) stepped microstrip feed (Chebyshev, 6 sections)", fontsize=FS + 2)

# (c) slot crossing and radial stub ---------------------------------------------------------------
ax = ax_c
draw_board(ax)
dim(ax, (X_SLOT0, -5), (X_THROAT, -5), S("L_slot"), txt=((X_SLOT0 + X_THROAT) / 2, -6.3),
    ext=[((X_SLOT0, 0), (X_SLOT0, -5.7)), ((X_THROAT, -W_SLOT / 2), (X_THROAT, -5.7))])
leader(ax, (X_THROAT - 0.6, -W_SLOT / 2), (X_THROAT + 5, -2.6), S("W_slot"), ha="left")
leader(ax, (X_FEED - W_MS_X / 2, -0.6), (X_FEED - 5, -2.6), r"$W_m = W_6$" + (f" = {W_MS_X:.4g} mm" if SHOW_VALUES else ""), ha="right")
ax_, ay_ = STUB_APEX
phi_l, phi_r = 90 - math.degrees(TILT - HALF), 90 - math.degrees(TILT + HALF)     # stub edges, from +x, CCW
phi_b = 90 - STUB_TILT                                                            # stub bisector
ray = lambda phi, r: (ax_ + r * math.cos(math.radians(phi)), ay_ + r * math.sin(math.radians(phi)))  # noqa: E731
line(ax, (ax_, ay_), ray(90, R_STUB + 1.5), ls="--", lw=0.7)
line(ax, (ax_, ay_), ray(phi_b, R_STUB + 1.5), ls="--", lw=0.7)
ax.add_patch(Arc((ax_, ay_), 6, 6, theta1=phi_r, theta2=phi_l, color=DIM, lw=0.8))
ax.text(*ray(phi_l - 12, 4.1), S("alpha"), fontsize=FS, ha="center", va="center", bbox=BOX, zorder=10)
ax.add_patch(Arc((ax_, ay_), 2 * (R_STUB + 0.8), 2 * (R_STUB + 0.8), theta1=phi_b, theta2=90, color=DIM, lw=0.8))
ax.text(*ray((phi_b + 90) / 2, R_STUB + 2.2), S("tilt"), fontsize=FS, ha="center", va="center", bbox=BOX)
dim(ax, (ax_, ay_), ray(phi_r + 15, R_STUB), S("R_stub"), txt=ray(phi_r + 15, R_STUB * 0.62))
ax.set_xlim(*C_XL)
ax.set_ylim(*C_YL)
ax.set_title("(c) slot crossing and radial stub", fontsize=FS + 2)

# (d) stack-up, not to scale ----------------------------------------------------------------------
ax = ax_d
ax.add_patch(Rectangle((0, 0), 10, 3, fc=FR4, ec="0.4", lw=0.5))
ax.add_patch(Rectangle((0, 3), 10, 0.45, fc=CU_TOP, ec="none"))
ax.add_patch(Rectangle((4, -0.45), 2, 0.45, fc=CU_BOT, ec="none"))
ax.text(5, 1.5, "FR4\n" + S("eps") + ", " + S("tand"), fontsize=FS, ha="center", va="center")
ax.text(5, 3.9, "ground plane, flare (Cu)", fontsize=FS - 1, ha="center", va="bottom")
ax.text(5, -0.9, "microstrip feed (Cu)", fontsize=FS - 1, ha="center", va="top")
dim(ax, (11, 0), (11, 3), S("h"), txt=(11.5, 1.5), ha="left", ext=[((10, 0), (11.7, 0)), ((10, 3), (11.7, 3))])
ax.set_xlim(-0.5, 13.5)
ax.set_ylim(-6, 9)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(d) stack-up (not to scale)", fontsize=FS + 2)

fig.legend(handles=[Patch(fc=CU_TOP, label="top copper (ground, flare, edge slots)"),
                    Patch(fc=CU_BOT, alpha=0.85, label="bottom copper (feed, radial stub)"),
                    Patch(fc=FR4, ec="0.4", label="FR4 substrate")],
           loc="lower center", ncol=3, fontsize=FS, frameon=False, bbox_to_anchor=(0.5, 0.06))
OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
print(f"saved {OUT}.png / .pdf")
