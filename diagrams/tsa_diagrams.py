"""
Draw the three classic endfire tapered slot antennas (Vivaldi, LTSA, CWSA)
side by side, in the style of Yngvesson et al. (1985), Fig. 1.

Usage:  python tsa_types.py            -> writes tsa_types.png
        python tsa_types.py --transparent
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ----------------------------------------------------------------------
# Geometry (arbitrary units, same for all three antennas)
# ----------------------------------------------------------------------
L_TAPER = 10.0   # length of the tapered section (feed -> aperture)
L_FEED = 1.5     # short uniform slotline before the taper
H_PLATE = 6.0    # plate height
W_FEED = 0.06    # half-width of the slotline at the feed
W_AP = 2.4       # half-width of the slot at the aperture (Vivaldi, LTSA)
W_CW = 0.55      # half-width of the constant-width slot (CWSA)
N = 400

METAL = "#9aa3ad"     # metal fill
EDGE = "#3b4148"      # outline
ARROW = "#c0392b"     # endfire arrow


def vivaldi(x):
    """Exponential taper: w(x) = w0 * exp(R x), with w(L) = W_AP."""
    R = np.log(W_AP / W_FEED) / L_TAPER
    return W_FEED * np.exp(R * x)


def ltsa(x):
    """Linear taper from W_FEED to W_AP."""
    return W_FEED + (W_AP - W_FEED) * x / L_TAPER


def cwsa(x):
    """Short linear taper, then a long constant-width slot."""
    x_t = 0.15 * L_TAPER
    return np.where(x < x_t, W_FEED + (W_CW - W_FEED) * x / x_t, W_CW)


ANTENNAS = [
    ("Vivaldi (exponential taper)", vivaldi),
    ("LTSA (linear taper)", ltsa),
    ("CWSA (constant-width slot)", cwsa),
]


def draw(ax, name, profile):
    x_feed = np.linspace(-L_FEED, 0, 50)
    x_tap = np.linspace(0, L_TAPER, N)
    x = np.concatenate([x_feed, x_tap])
    w = np.concatenate([np.full_like(x_feed, W_FEED), profile(x_tap)])

    # Antenna is drawn vertically: feed at the bottom, aperture (and the
    # endfire direction) at the top. Horizontal axis = across the slot.
    top = H_PLATE / 2

    # Left and right metal fins (plate minus slot)
    ax.fill_betweenx(x, w, top, color=METAL, lw=0)
    ax.fill_betweenx(x, -top, -w, color=METAL, lw=0)

    # Outlines: slot edges and plate border
    for s in (1, -1):
        ax.plot(s * w, x, color=EDGE, lw=1.2)
        ax.plot([s * top, s * top], [x[0], x[-1]], color=EDGE, lw=1.2)
        ax.plot([s * w[-1], s * top], [x[-1], x[-1]], color=EDGE, lw=1.2)
    ax.plot([-top, top], [x[0], x[0]], color=EDGE, lw=1.2)

    # Feed point marker
    y_feed = -L_FEED * 0.35
    ax.plot(0, y_feed, marker="o", ms=4, color=EDGE)
    ax.annotate("feed", (0, y_feed), xytext=(0, -L_FEED - 1.0),
                ha="center", va="center", fontsize=10, color=EDGE,
                arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.8,
                                shrinkA=6, shrinkB=0))

    # Endfire direction
    ax.add_patch(FancyArrowPatch((0, L_TAPER + 0.4), (0, L_TAPER + 3.0),
                                 arrowstyle="-|>", mutation_scale=18,
                                 color=ARROW, lw=2))
    ax.text(0.35, L_TAPER + 1.7, "endfire", ha="left", va="center",
            fontsize=10, color=ARROW)

    ax.text(0.5, -0.02, name, transform=ax.transAxes, ha="center",
            va="top", fontsize=10)

    ax.set_xlim(-top - 0.3, top + 0.3)
    ax.set_ylim(-L_FEED - 1.5, L_TAPER + 3.3)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--output", default="tsa_types.png")
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 6.2))
    for ax, (name, prof) in zip(axes, ANTENNAS):
        draw(ax, name, prof)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight",
                transparent=args.transparent)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()