"""
Annotated top view of a microstrip-fed Vivaldi antenna:
ground plane with exponential taper, slotline and circular cavity (top layer),
microstrip feed with radial stub forming the microstrip-to-slotline balun
(bottom layer, drawn semi-transparent on top). Not to scale.

Usage:  python vivaldi_anatomy.py              -> writes vivaldi_anatomy.png
        python vivaldi_anatomy.py --transparent
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge, Polygon, FancyArrowPatch, Patch

# ----------------------------------------------------------------------
# Geometry (arbitrary units, illustrative only)
# ----------------------------------------------------------------------
BOARD_L = 160.0       # board length (feed side -> aperture)
BOARD_H = 120.0       # board height
X_CAV = 22.0          # cavity centre
R_CAV = 9.0           # cavity radius
X_TAPER = 52.0        # start of the exponential taper
W_SLOT = 0.6          # half-width of the slotline
W_AP = 46.0           # half-width of the aperture
X_MS = 42.0           # where the microstrip crosses the slotline
MS_W_FEED = 2.6       # 50-ohm section width (drawn)
MS_W_TR = 1.6         # narrower section near the crossing (drawn)
STUB_R = 15.0         # radial stub radius
STUB_ANGLE = 80.0     # radial stub opening angle (deg)

METAL = "#9aa3ad"
EDGE = "#3b4148"
MSTRIP = "#d9822b"
TEXT = "#22262b"
ARROW = "#c0392b"


def half_width(x):
    """Slot half-width along the antenna: slotline, then exponential taper."""
    R = np.log(W_AP / W_SLOT) / (BOARD_L - X_TAPER)
    return np.where(x < X_TAPER, W_SLOT, W_SLOT * np.exp(R * (x - X_TAPER)))


def draw(ax):
    top, bot = BOARD_H / 2, -BOARD_H / 2

    # --- Top layer: ground plane -------------------------------------
    ax.add_patch(Rectangle((0, bot), BOARD_L, BOARD_H, fc=METAL, ec="none", zorder=1))

    # Slot (slotline + taper) cut out of the metal
    x = np.linspace(X_CAV, BOARD_L, 600)
    w = half_width(x)
    slot = np.vstack([np.column_stack([x, w]), np.column_stack([x[::-1], -w[::-1]])])
    ax.add_patch(Polygon(slot, closed=True, fc="white", ec="none", zorder=2))
    ax.add_patch(Circle((X_CAV, 0), R_CAV, fc="white", ec=EDGE, lw=1.2, zorder=3))

    # Outlines: board border (open at the aperture) and slot edges
    ax.plot([BOARD_L, 0, 0, BOARD_L], [top, top, bot, bot], color=EDGE, lw=1.2, zorder=3)
    ax.plot([BOARD_L, BOARD_L], [W_AP, top], color=EDGE, lw=1.2, zorder=3)
    ax.plot([BOARD_L, BOARD_L], [bot, -W_AP], color=EDGE, lw=1.2, zorder=3)
    xs = x[x > X_CAV + R_CAV * 0.99]
    for s in (1, -1):
        ax.plot(xs, s * half_width(xs), color=EDGE, lw=1.2, zorder=3)

    # --- Bottom layer: microstrip feed + radial stub ------------------
    kw = dict(fc=MSTRIP, ec="#8a4a10", lw=0.8, alpha=0.9, zorder=4)
    y_step = -25.0
    ax.add_patch(Rectangle((X_MS - MS_W_FEED / 2, bot), MS_W_FEED, y_step - bot, **kw))
    ax.add_patch(Rectangle((X_MS - MS_W_TR / 2, y_step), MS_W_TR, 8.0 - y_step, **kw))
    ax.add_patch(Wedge((X_MS, 8.0), STUB_R, 90 - STUB_ANGLE / 2, 90 + STUB_ANGLE / 2, **kw))

    # SMA connector at the board edge
    ax.add_patch(Rectangle((X_MS - 5, bot - 7), 10, 7, fc="#c9a227", ec=EDGE, lw=1, zorder=4))

    # --- Labels with arrows ------------------------------------------
    ap = dict(arrowstyle="-|>", color=TEXT, lw=0.9, shrinkA=2, shrinkB=1, mutation_scale=10)

    def label(text, xy, xytext, ha="center"):
        ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=10,
                    color=TEXT, arrowprops=ap, zorder=6)

    x_tp = 118.0
    label("Cavity\n", (X_CAV - R_CAV * 0.6, R_CAV * 0.8), (-12, 84))
    label("Radial stub\n(open circuit)", (X_MS, 8 + STUB_R * 0.8), (45, 84))
    label("Slotline", (X_TAPER - 4, W_SLOT), (95, 84))
    label("Exponential taper", (x_tp, float(half_width(np.array(x_tp)))), (140, 84))
    label("Aperture", (BOARD_L, W_AP * 0.75), (BOARD_L + 22, 50), ha="left")
    label("Microstrip to slotline transition", (X_MS + 1.5, 0.0), (110, -84))
    label("50 Ω microstrip\n", (X_MS - MS_W_FEED / 2, -42), (-12, -84))
    label("SMA connector", (X_MS + 5, bot - 3.5), (45, -84))

    # Legend
    ax.legend(handles=[Patch(fc=METAL, ec=EDGE, label="Ground plane"),
                       Patch(fc=MSTRIP, ec="#8a4a10", label="Microstrip")],
              loc="lower right", bbox_to_anchor=(0.85, 0.1), fontsize=9, frameon=False)

    ax.set_xlim(-45, BOARD_L + 55)
    ax.set_ylim(-100, 100)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--output", default="vivaldi_anatomy.png")
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(10, 7.5))
    draw(ax)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight",
                transparent=args.transparent)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()