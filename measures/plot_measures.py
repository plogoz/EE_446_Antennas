"""Plot the measurement datasets stored in this folder.

Generates PNG figures in ./plots:
  * gain.png             -> realized gain vs frequency
  * s11.png              -> S11 (log mag) of TXT101 / TXT102 VNA measurements
  * pattern_polar.png    -> normalized azimuth pattern for selected frequencies
  * pattern_heatmap.png  -> normalized pattern vs frequency and azimuth
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plots")
os.makedirs(OUT, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Realized gain
# --------------------------------------------------------------------------
def plot_gain():
    data = np.loadtxt(os.path.join(HERE, "gain_meas_gain.csv"),
                      delimiter=",", skiprows=1)
    f_ghz, gain = data[:, 0], data[:, 1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(f_ghz, gain, "o-", ms=3, lw=1.2, color="tab:blue")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Realized gain (dBi)")
    ax.set_title("Vivaldi antenna - realized gain")
    ax.grid(True, alpha=0.4)
    ax.set_xlim(f_ghz.min(), f_ghz.max())

    peak_idx = np.argmax(gain)
    ax.annotate(f"max {gain[peak_idx]:.2f} dBi @ {f_ghz[peak_idx]:.2f} GHz",
                xy=(f_ghz[peak_idx], gain[peak_idx]),
                xytext=(-130, -30), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="k"), fontsize=9)

    fig.tight_layout()
    path = os.path.join(OUT, "gain.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"gain     -> {path}  (max {gain[peak_idx]:.2f} dBi @ {f_ghz[peak_idx]:.2f} GHz)")


# --------------------------------------------------------------------------
# 2. S11 measurements (HP8720D)
# --------------------------------------------------------------------------
def load_vna_csv(filename):
    # 12 header lines, then "freq_Hz,level_dB," rows
    data = np.loadtxt(os.path.join(HERE, filename), delimiter=",",
                      skiprows=12, usecols=(0, 1))
    return data[:, 0] / 1e9, data[:, 1]


def matched_band(f, s11, level=-10.0):
    """Frequency range(s) where s11 < level."""
    ok = s11 < level
    if not ok.any():
        return []
    bands, start = [], None
    for i, m in enumerate(ok):
        if m and start is None:
            start = i
        elif not m and start is not None:
            bands.append((f[start], f[i - 1]))
            start = None
    if start is not None:
        bands.append((f[start], f[-1]))
    return bands


def plot_s11():
    files = ["TXT101.CSV", "TXT102.CSV"]
    colors = ["tab:red", "tab:orange"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for fname, c in zip(files, colors):
        f, s11 = load_vna_csv(fname)
        ax.plot(f, s11, lw=1.3, color=c, label=f"{fname} (S11)")
        bands = matched_band(f, s11)
        for lo, hi in bands:
            print(f"{fname}: S11 < -10 dB from {lo:.3f} to {hi:.3f} GHz")
        ax.fill_between(f, s11, -10, where=s11 < -10, color=c, alpha=0.15)

    ax.axhline(-10, color="k", ls="--", lw=1, label="-10 dB")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 (dB)")
    ax.set_title("S11 reflection coefficient - HP8720D measurements")
    ax.set_xlim(1, 9)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(OUT, "s11.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"s11      -> {path}")


# --------------------------------------------------------------------------
# 3. Radiation pattern (normalized, azimuth cut)
# --------------------------------------------------------------------------
def load_pattern():
    data = np.loadtxt(os.path.join(HERE, "vivaldi_pattern_pattern_all_freq.csv"),
                      delimiter=",", skiprows=1)
    f, az, el, pn = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    freqs = np.unique(f)
    azims = np.unique(az)
    # grid [frequency, azimuth]
    grid = np.full((len(freqs), len(azims)), np.nan)
    fi = np.searchsorted(freqs, f)
    ai = np.searchsorted(azims, az)
    grid[fi, ai] = pn
    return freqs, azims, el, grid


def plot_pattern_polar(freqs, azims, grid, selected=(2, 3, 4, 5, 6)):
    sel = [fq for fq in selected if np.any(np.isclose(freqs, fq))]
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(len(sel) - 1, 1)) for i in range(len(sel))]

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection="polar")
    theta = np.deg2rad(azims)
    for fq, c in zip(sel, colors):
        row = grid[np.searchsorted(freqs, fq)]
        ax.plot(theta, row, lw=1.5, color=c, label=f"{fq:g} GHz")
    ax.set_theta_zero_location("N")   # 0 deg at top
    ax.set_theta_direction(-1)        # clockwise
    ax.set_thetagrids(np.arange(0, 360, 30),
                      labels=["0\u00b0", "30\u00b0", "60\u00b0", "90\u00b0", "120\u00b0", "150\u00b0",
                              "180\u00b0", "-150\u00b0", "-120\u00b0", "-90\u00b0", "-60\u00b0", "-30\u00b0"])
    ax.set_rlim(-30, 0)
    ax.set_rticks(np.arange(0, -31, -5))
    # radial scale along the 0 deg axis, 5 dB per step
    ax.set_rlabel_position(0)
    ax.tick_params(axis="y", labelsize=8)  # radial tick labels
    ax.set_title("Normalized azimuth pattern (elevation = 0 deg)", pad=20)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, 1.05), fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT, "pattern_polar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"polar    -> {path}")


def plot_pattern_heatmap(freqs, azims, grid, floor=-30.0):
    z = np.clip(grid, floor, 0)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(azims, freqs, z, cmap="inferno", vmin=floor, vmax=0,
                       shading="nearest")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Normalized pattern (dB)")
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Frequency (GHz)")
    ax.set_title("Normalized azimuth pattern vs frequency (elevation = 0 deg)")
    ax.set_xticks(np.arange(-180, 181, 45))
    fig.tight_layout()
    path = os.path.join(OUT, "pattern_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"heatmap  -> {path}")


if __name__ == "__main__":
    plot_gain()
    plot_s11()
    freqs, azims, el, grid = load_pattern()
    print(f"pattern  : {len(freqs)} frequencies ({freqs.min():g}-{freqs.max():g} GHz), "
          f"{len(azims)} azimuth angles, elevation = {np.unique(el)} deg")
    plot_pattern_polar(freqs, azims, grid)
    plot_pattern_heatmap(freqs, azims, grid)
