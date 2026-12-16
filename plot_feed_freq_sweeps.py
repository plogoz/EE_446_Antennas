"""Compare S11 across transformer design frequencies f0, for the bent and straight feeds.

Reads results/feed_freq_sweeps/*.csv (HFSS exports). The case (bent/straight) and
f0 are parsed from the file names, which use mixed conventions such as
"S11 bent f0 3_24.csv" or "S11 straight f_0 3_24_GHz.csv".
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).parent / "results" / "feed_freq_sweeps"
OUT = SRC / "plots"
OUT.mkdir(exist_ok=True)

CASES = ["bent", "straight"]
PATTERN = re.compile(r"S11 (bent|straight) f_?0[ _](\d+)_(\d+)", re.IGNORECASE)

# data[case][f0] = (freq, s11_dB)
data = {c: {} for c in CASES}
for path in sorted(SRC.glob("*.csv")):
    m = PATTERN.match(path.stem)
    if not m:
        print(f"Skipping unrecognised file: {path.name}")
        continue
    case, f0 = m.group(1).lower(), float(f"{m.group(2)}.{m.group(3)}")
    df = pd.read_csv(path)
    data[case][f0] = (df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy())

all_curves = [c for case in data.values() for c in case.values()]
ymin = 5 * np.floor(min(s.min() for _, s in all_curves) / 5)
ymax = 0.0
xlim = (min(f.min() for f, _ in all_curves), max(f.max() for f, _ in all_curves))

# One colour per f0, identical in every figure
all_f0 = sorted({f0 for case in data.values() for f0 in case})
cmap = plt.get_cmap("viridis")
COLORS = {f0: cmap(i / max(len(all_f0) - 1, 1) * 0.9) for i, f0 in enumerate(all_f0)}


def style(ax, legend=True):
    ax.axhline(-10, color="k", ls="--", lw=1, label="-10 dB")
    ax.set_xlim(*xlim)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel(r"$|S_{11}|$ [dB]")
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", alpha=0.2)
    ax.minorticks_on()
    if legend:
        ax.legend(loc="lower right")


def plot_case(ax, case, mark_f0=True):
    for f0, (f, s) in sorted(data[case].items()):
        ax.plot(f, s, color=COLORS[f0], lw=1.8, label=f"$f_0$ = {f0:g} GHz")
        if mark_f0:
            ax.axvline(f0, color=COLORS[f0], ls=":", lw=1, alpha=0.8)


# One figure per case: all f0 overlaid
for case in CASES:
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_case(ax, case)
    ax.set_title(f"S11 — {case} transformer, design-frequency sweep")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"S11 {case} f0 sweep.png", dpi=200)
    plt.close(fig)

# Side by side: bent vs straight
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, case in zip(axes, CASES):
    plot_case(ax, case)
    ax.set_title(f"{case} transformer")
    style(ax)
axes[1].set_ylabel("")
fig.suptitle("S11 — design-frequency sweep, bent vs straight")
fig.tight_layout()
fig.savefig(OUT / "S11 bent vs straight f0 sweep.png", dpi=200)
plt.close(fig)

# One figure per f0: bent vs straight directly overlaid
for f0 in all_f0:
    fig, ax = plt.subplots(figsize=(8, 5))
    for case, ls in zip(CASES, ["-", "--"]):
        if f0 in data[case]:
            f, s = data[case][f0]
            ax.plot(f, s, color=COLORS[f0], ls=ls, lw=1.8, label=case)
    ax.axvline(f0, color="grey", ls=":", lw=1)
    ax.set_title(f"S11 — bent vs straight, $f_0$ = {f0:g} GHz")
    style(ax)
    fig.tight_layout()
    tag = f"{f0:g}".replace(".", "_")
    fig.savefig(OUT / f"S11 bent vs straight f0 {tag} GHz.png", dpi=200)
    plt.close(fig)

print(f"Saved plots to {OUT} (y range {ymin:.0f} to {ymax:.0f} dB)")
for case in CASES:
    print(f"  {case}: f0 = {sorted(data[case])}")
