"""Plot every CSV dataset of this results/ folder with matplotlib (run from anywhere: uv run python results/plot_results.py).

Per design folder (TSA_optimetrics, intial_design, optimized_slots, final_design) -> <folder>/plots/:
  * S11 <design>.png            -> |S11| vs frequency, shared axes over all designs
  * Max gain <design>.png       -> peak gain (phi = 0, theta = 90) vs frequency, shared axes over all designs
  * Radiation pattern polar.png -> one polar plot per frequency (theta = 90 deg cut), shared radial scale
  * Radiation pattern.png       -> the same cuts overlaid in Cartesian coordinates, shared axes
feed_compare/ (three feed variants, S11 only) -> feed_compare/plots/, same style as plot_feed_compare.py
results/comparison/ -> S11, gain and polar patterns of the four designs overlaid.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent          # the results/ folder holding the data folders
COMPARISON = RESULTS / "comparison"

DESIGNS = {  # folder -> label
    "TSA_optimetrics": "TSA optimetrics",
    "intial_design": "initial design",
    "optimized_slots": "optimized slots",
    "final_design": "final design",
}
DESIGN_COLORS = {"TSA optimetrics": "#7f7f7f", "initial design": "#1f77b4",
                 "optimized slots": "#ff7f0e", "final design": "#d62728"}
FEEDS = {"taper": "#1f77b4", "straight transformer": "#d62728", "bend transformer": "#2ca02c"}
FREQ_COLORS = {2.0: "#2ca02c", 4.5: "#17becf", 6.0: "#1f77b4", 7.0: "#9467bd"}   # same as the HFSS exports


def find(folder, prefix):
    files = [p for p in folder.glob("*.csv") if p.name.startswith(prefix)]
    if len(files) != 1:
        raise FileNotFoundError(f"expected one '{prefix}*.csv' in {folder}, found {files}")
    return files[0]


def load_design(folder):
    """Read the three CSVs of a design folder."""
    s11 = pd.read_csv(find(folder, "S11"))
    gain_files = [p for p in folder.glob("*.csv") if "gain" in p.name.lower()]
    if len(gain_files) != 1:
        raise FileNotFoundError(f"expected one gain csv in {folder}, found {gain_files}")
    gain = pd.read_csv(gain_files[0])
    pattern = pd.read_csv(find(folder, "Radiation"))
    return {
        "s11": (s11.iloc[:, 0].to_numpy(float), s11.iloc[:, 1].to_numpy(float)),
        "gain": (gain["Freq [GHz]"].to_numpy(float), gain["dB(GainTotal) []"].to_numpy(float)),
        "pattern": pattern.rename(columns={"Freq [GHz]": "f", "Theta [deg]": "theta", "Phi [deg]": "phi",
                                           "dB10normalize(GainTotal) []": "g"}),
    }


# ---- shared scales (same for every design) ---------------------------------------------------
data = {label: load_design(RESULTS / folder) for folder, label in DESIGNS.items()}

S11_YMIN = 5 * np.floor(min(d["s11"][1].min() for d in data.values()) / 5)
S11_XLIM = (1.0, 8.0)
GAIN_YLIM = (np.floor(min(d["gain"][1].min() for d in data.values())),
             np.ceil(max(d["gain"][1].max() for d in data.values())))
GAIN_XLIM = (2.0, 7.0)
FREQS = sorted(data["final design"]["pattern"]["f"].unique())
PATTERN_RMAX = -40.0          # dB, outer ring of the polar plots (all designs stay above it)
PATTERN_YLIM = (PATTERN_RMAX, 0.0)


def matched_bands(f, s, level=-10.0):
    """Frequency intervals where s < level (ends at the last point still below the level)."""
    ok = (s < level).astype(int)
    d = np.diff(ok)
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1) + 1
    if ok[0]:
        starts = np.r_[0, starts]
    if ok[-1]:
        ends = np.r_[ends, len(f)]
    return [(f[a], f[b - 1]) for a, b in zip(starts, ends)]


def band_text(f, s, level=-10.0):
    """Human-readable frequency intervals where s < level, for the legend."""
    bands = matched_bands(f, s, level)
    if not bands:
        return f"< {level:g} dB: none"
    return f"< {level:g} dB: " + ", ".join(f"{a:g}–{b:g} GHz" if a != b else f"{a:g} GHz" for a, b in bands)


def style_s11(ax, title):
    ax.set_xlim(*S11_XLIM)
    ax.set_ylim(S11_YMIN, 0)
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel(r"$|S_{11}|$ [dB]")
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", alpha=0.2)
    ax.minorticks_on()
    ax.legend(loc="lower right", fontsize=9)


def plot_s11(ax, label, f, s, color, title):
    if "-10 dB" not in ax.get_legend_handles_labels()[1]:
        ax.axhline(-10, color="k", ls="--", lw=1, label="-10 dB")
    ax.plot(f, s, color=color, lw=1.8, label=label)
    style_s11(ax, title)
    print(f"  {label}: {band_text(f, s)}")


def plot_gain(ax, label, f, g, color, title, annotate=True, legend=True):
    ax.plot(f, g, "o-", color=color, ms=5, lw=1.8, label=label)
    if annotate:
        i = np.argmax(g)
        ax.annotate(f"max {g[i]:.2f} dBi @ {f[i]:.1f} GHz", xy=(f[i], g[i]), xytext=(0, -22),
                    textcoords="offset points", ha="center", fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="k"))
    ax.set_xlim(*GAIN_XLIM)
    ax.set_ylim(*GAIN_YLIM)
    ax.set_xticks(np.arange(2, 7.5, 0.5))
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("Gain [dBi]")
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    if legend:
        ax.legend(loc="upper left", fontsize=9)


def polar_axis(fig, rect, title):
    """Polar axis laid out like the HFSS export: phi = 0 at the top, increasing clockwise."""
    ax = fig.add_subplot(rect, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0, 360, 30))
    ax.set_rlim(*PATTERN_YLIM)
    ax.set_rlabel_position(15)     # between two grid lines, away from the main lobe at phi = 0
    ax.set_rticks(np.arange(-8, PATTERN_RMAX, -8))      # no "0" label: it would collide with the rim
    ax.set_title(title, pad=10)
    ax.grid(True, alpha=0.5)
    return ax


def cut(pattern, f):
    d = pattern[pattern["f"] == f].sort_values("phi")
    return d["phi"].to_numpy(float), d["g"].to_numpy(float)


def plot_pattern_polar(fig, curves, freqs, one_curve_per_subplot=False):
    """One polar subplot per frequency; every curve of a subplot shares the radial scale.
    curves: list of (pattern, color, label). one_curve_per_subplot: subplot i draws only curves[i] (used to
    show the frequencies of one design in different colours), otherwise every subplot draws every curve."""
    ncols = 2
    nrows = int(np.ceil(len(freqs) / ncols))
    for i, f in enumerate(freqs):
        ax = polar_axis(fig, nrows * 100 + ncols * 10 + i + 1, f"f = {f:g} GHz, theta = 90°")
        shown = [curves[i]] if one_curve_per_subplot else curves
        for pat, c, lab in shown:
            phi, g = cut(pat, f)
            ax.plot(np.radians(phi), np.maximum(g, PATTERN_RMAX), color=c, lw=1.8, label=lab)
    handles, labels_ = [], []
    for ax in fig.axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels_:
                handles.append(h)
                labels_.append(l)
    if handles:
        fig.legend(handles, labels_, loc="center right", frameon=False)


def plot_pattern_cartesian(ax, pattern, freqs, colors, title):
    for f, c in zip(freqs, colors):
        phi, g = cut(pattern, f)
        ax.plot(phi, g, color=c, lw=1.8, label=f"{f:g} GHz")
    ax.set_xlim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.set_ylim(*PATTERN_YLIM)
    ax.set_xlabel(r"$\varphi$ [deg]")
    ax.set_ylabel("Normalized gain [dB]")
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower center", ncol=len(freqs))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  {path.relative_to(RESULTS)}")


# ---- feed comparison (same output as plot_feed_compare.py) ------------------------------------
print("feed_compare")
feed = {}
for name in FEEDS:
    df = pd.read_csv(find(RESULTS / "feed_compare", f"S11 {name}"))
    feed[name] = (df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float))
feed_ymin = 5 * np.floor(min(s.min() for _, s in feed.values()) / 5)
feed_xlim = (min(f.min() for f, _ in feed.values()), max(f.max() for f, _ in feed.values()))
for name, compare in [(n, False) for n in FEEDS] + [("comparison", True)]:
    fig, ax = plt.subplots(figsize=(8, 5))
    for variant, (f, s) in feed.items():
        if not compare and variant != name:
            continue
        ax.plot(f, s, color=FEEDS[variant], lw=1.8, label=variant)
        print(f"  {variant}: {band_text(f, s)}")
    ax.axhline(-10, color="k", ls="--", lw=1, label="-10 dB")
    ax.set_xlim(*feed_xlim)
    ax.set_ylim(feed_ymin, 0)
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel(r"$|S_{11}|$ [dB]")
    ax.set_title("S11 — feed comparison" if compare else f"S11 — {name}")
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", alpha=0.2)
    ax.minorticks_on()
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, RESULTS / "feed_compare" / "plots" / ("S11 comparison.png" if compare else f"S11 {name}.png"))

# ---- one figure set per design ----------------------------------------------------------------
for label, d in data.items():
    print(label)
    out = RESULTS / [k for k, v in DESIGNS.items() if v == label][0] / "plots"
    color = DESIGN_COLORS[label]

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_s11(ax, label, *d["s11"], color, f"S11 — {label}")
    fig.tight_layout()
    save(fig, out / f"S11 {label}.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_gain(ax, label, *d["gain"], color, f"Maximum gain — {label}", legend=False)
    fig.tight_layout()
    save(fig, out / f"Max gain {label}.png")

    fig = plt.figure(figsize=(12, 6.5))
    plot_pattern_polar(fig, [(d["pattern"], FREQ_COLORS[f], f"{f:g} GHz") for f in FREQS], FREQS,
                       one_curve_per_subplot=True)
    fig.subplots_adjust(left=0.05, right=0.88, top=0.9, bottom=0.05, wspace=0.35, hspace=0.45)
    save(fig, out / "Radiation pattern polar.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_pattern_cartesian(ax, d["pattern"], FREQS, [FREQ_COLORS[f] for f in FREQS],
                           f"Radiation pattern — {label} (theta = 90°)")
    fig.tight_layout()
    save(fig, out / "Radiation pattern.png")

# ---- design comparison -------------------------------------------------------------------------
print("comparison")
labels = list(data)
colors = [DESIGN_COLORS[l] for l in labels]
patterns = [data[l]["pattern"] for l in labels]

fig, ax = plt.subplots(figsize=(8, 5))
for label in labels:
    plot_s11(ax, label, *data[label]["s11"], DESIGN_COLORS[label], "S11 — design comparison")
fig.tight_layout()
save(fig, COMPARISON / "S11 comparison.png")

fig, ax = plt.subplots(figsize=(8, 5))
for label in labels:
    plot_gain(ax, label, *data[label]["gain"], DESIGN_COLORS[label], "Maximum gain — design comparison",
              annotate=False)
fig.tight_layout()
save(fig, COMPARISON / "Max gain comparison.png")

fig = plt.figure(figsize=(12, 6.5))
plot_pattern_polar(fig, list(zip(patterns, colors, labels)), FREQS)
fig.subplots_adjust(left=0.05, right=0.88, top=0.9, bottom=0.05, wspace=0.35, hspace=0.45)
save(fig, COMPARISON / "Radiation pattern polar comparison.png")

fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
for ax, f in zip(axs.flat, FREQS):
    for pat, c, lab in zip(patterns, colors, labels):
        phi, g = cut(pat, f)
        ax.plot(phi, g, color=c, lw=1.8, label=lab)
    ax.set_xlim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.set_ylim(*PATTERN_YLIM)
    ax.set_title(f"f = {f:g} GHz")
    ax.grid(True, alpha=0.4)
    ax.set_xlabel(r"$\varphi$ [deg]")
axs.flat[0].set_ylabel("Normalized gain [dB]")
axs.flat[2].set_ylabel("Normalized gain [dB]")
axs.flat[0].legend(loc="lower center")
fig.suptitle("Radiation pattern (theta = 90°) — design comparison")
fig.tight_layout()
save(fig, COMPARISON / "Radiation pattern comparison.png")
