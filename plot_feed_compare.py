"""Plot S11 of the feed variants in results/feed_compare with a shared y scale."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).parent / "results" / "feed_compare"
OUT = SRC / "plots"
OUT.mkdir(exist_ok=True)

VARIANTS = ["taper", "straight transformer", "bend transformer"]
COLORS = {"taper": "#1f77b4", "straight transformer": "#d62728", "bend transformer": "#2ca02c"}

data = {}
for name in VARIANTS:
    df = pd.read_csv(SRC / f"S11 {name}.csv")
    data[name] = (df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy())

# Shared y limits: rounded to 5 dB, covering every curve
ymin = 5 * np.floor(min(s.min() for _, s in data.values()) / 5)
ymax = 0.0
xlim = (min(f.min() for f, _ in data.values()), max(f.max() for f, _ in data.values()))


def style(ax):
    ax.axhline(-10, color="k", ls="--", lw=1, label="-10 dB")
    ax.set_xlim(*xlim)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel(r"$|S_{11}|$ [dB]")
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", alpha=0.2)
    ax.minorticks_on()
    ax.legend(loc="lower right")


for name, (f, s) in data.items():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(f, s, color=COLORS[name], lw=1.8, label=name)
    ax.set_title(f"S11 — {name}")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"S11 {name}.png", dpi=200)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
for name, (f, s) in data.items():
    ax.plot(f, s, color=COLORS[name], lw=1.8, label=name)
ax.set_title("S11 — feed comparison")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "S11 comparison.png", dpi=200)
plt.close(fig)

print(f"Saved plots to {OUT} (y range {ymin:.0f} to {ymax:.0f} dB)")
