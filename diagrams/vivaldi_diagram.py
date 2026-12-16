"""
Vivaldi antenna schematic
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle, FancyArrowPatch

# ----------------------------------------------------------------------------
# Design parameters (mm, GHz) — edit these
# ----------------------------------------------------------------------------
L      = 110.0   # taper length
Wa     = 60.0    # mouth (aperture) width  -> f_low ~ c / (2 Wa)
s      = 0.6     # slot width at the throat
R      = 0.045   # opening rate (1/mm)
W      = 80.0    # board width
stub   = 14.0    # straight slotline between cavity and throat
r_cav  = 6.0     # radius of the circular slot cavity
back   = 10.0    # board margin behind the cavity
f_high = 7.0    # GHz, example "high" frequency
f_low  = 2.0     # GHz, example "low" frequency

C0 = 299.792458  # speed of light in mm/ns  -> lambda[mm] = C0 / f[GHz]

# ----------------------------------------------------------------------------
# Taper geometry
# ----------------------------------------------------------------------------
x1, y1 = 0.0, s / 2
x2, y2 = L, Wa / 2
den = np.exp(R * x2) - np.exp(R * x1)
C1 = (y2 - y1) / den
C2 = (y1 * np.exp(R * x2) - y2 * np.exp(R * x1)) / den

x = np.linspace(0, L, 400)
y = C1 * np.exp(R * x) + C2


def x_where_gap(gap):
    """Position along the taper where the slot width equals `gap`."""
    return np.log((gap / 2 - C2) / C1) / R


x_cav = -stub - r_cav            # cavity centre
x_board0 = x_cav - r_cav - back  # back edge of the board

lam_h, lam_l = C0 / f_high, C0 / f_low
xh = x_where_gap(lam_h / 2)
xl = x_where_gap(lam_l / 2)
f_cut = C0 / (2 * Wa)            # mouth = lambda/2

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
})
COPPER    = "#C8875A"
COPPER_E  = "#8A5530"
SUBSTRATE = "#E9EEF2"
SUB_E     = "#9AA7B2"
HIGH      = "#D1495B"
LOW       = "#2E6FB7"
INK       = "#333333"
MUTED     = "#6B6B6B"

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_aspect("equal")
ax.axis("off")

# Substrate
ax.add_patch(Rectangle((x_board0, -W / 2), L - x_board0, W,
                       fc=SUBSTRATE, ec=SUB_E, lw=0.8, zorder=1))

# Metal: solid copper behind the cavity, then the two fins
ax.add_patch(Rectangle((x_board0, -W / 2), x_cav - x_board0, W,
                       fc=COPPER, ec="none", zorder=2))
for sign in (+1, -1):
    edge_x = np.concatenate(([x_cav], x))
    edge_y = np.concatenate(([s / 2], y)) * sign
    pts = np.column_stack([
        np.concatenate((edge_x, [L, x_cav])),
        np.concatenate((edge_y, [sign * W / 2, sign * W / 2])),
    ])
    ax.add_patch(Polygon(pts, closed=True, fc=COPPER, ec="none", zorder=2))
    line_x = np.concatenate(([x_cav + np.sqrt(r_cav**2 - (s / 2)**2)], x))
    ax.plot(line_x, edge_y, color=COPPER_E, lw=0.9, zorder=4)

# Circular cavity (slot open-circuit)
ax.add_patch(Circle((x_cav, 0), r_cav, fc=SUBSTRATE, ec=COPPER_E,
                    lw=0.9, zorder=3))
# Board outline on top
ax.add_patch(Rectangle((x_board0, -W / 2), L - x_board0, W, fc="none",
                       ec=COPPER_E, lw=0.9, zorder=5))

ax.annotate("Cavity", xy=(x_cav - r_cav * 0.7, r_cav * 0.7),
            xytext=(x_board0, W / 2 + 10), ha="left", va="bottom",
            fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))

# Slotline: the narrow part of the slot where the wave is still bound
x_sl = 0.2 * L   # point on the narrow slot to label
y_sl = C1 * np.exp(R * x_sl) + C2
ax.annotate("Slotline", xy=(x_sl, y_sl),
            xytext=(x_sl + 6, W / 2 + 10), ha="left", va="bottom",
            fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))

# E-field arrows across the gap at the two radiating positions
for xr, col, f, ha in ((xh, HIGH, f_high, "right"), (xl, LOW, f_low, "left")):
    yr = C1 * np.exp(R * xr) + C2
    ax.plot([xr, xr], [W / 2 + 3, -W / 2 - 3], ls=(0, (3, 3)),
            color=col, lw=1.0, zorder=5)
    ax.add_patch(FancyArrowPatch((xr, yr - 0.4), (xr, -yr + 0.4),
                                 arrowstyle="-|>", mutation_scale=12,
                                 color=col, lw=1.8, zorder=6))
    ax.text(xr + (1.5 if ha == "left" else -1.5), W / 2 + 5,
            f"{f:g} GHz radiates",
            ha=ha, va="bottom", fontsize=9, color=col)

# End-fire beam
ax.add_patch(FancyArrowPatch((L + 7, 0), (L + 33, 0), arrowstyle="-|>",
                             mutation_scale=18, color=INK, lw=2.0))
ax.text(L + 35, 0, "End-fire\nbeam", va="center", ha="left", fontsize=10,
        color=INK)

# Region brackets under the board
yb = -W / 2 - 8


def bracket(xa, xb, label):
    ax.plot([xa, xa, xb, xb], [yb + 2, yb, yb, yb + 2], color=INK, lw=0.8)
    ax.text((xa + xb) / 2, yb - 3, label, ha="center", va="top",
            fontsize=9.5, color=INK)

bracket(0.5, xh - 0.5, "Propagating region\n(< λ/2)")
bracket(xh + 0.5, L, "Radiating region\n(≳ λ/2)")


ax.set_xlim(x_board0 - 6, L + 52)
ax.set_ylim(-W / 2 - 42, W / 2 + 22)

plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"vivaldi_diagram.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
print(f"high f at x = {xh:.1f} mm, low f at x = {xl:.1f} mm, "
      f"cut-off ≈ {f_cut:.2f} GHz")