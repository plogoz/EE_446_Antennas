# File name: feed_compare_hfss.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg
# File created: 27.11.2026

"""
Goal of this script: compare two microstrip -> slotline feeds of the Vivaldi antenna in Ansys HFSS.

    "current"  the feed of vivaldi_hfss.py: 50-ohm line, linear taper to ~100 ohm, overshoot, tilted radial stub
    "stepped"  the feed of Schéma_stripline_slotline.pdf, dimensioned by code_python/sizing.py (all its inputs are
               set in cell 2 of sizing.py): N-section Chebyshev transformer 50 ohm -> ZT (default n^2 Zos, tunable),
               widths W1..Wn, lengths L1..Ln. The last section Wn crosses the slot and continues to MS_OVERSHOOT
               past the slot centre (like the current feed), then a 90 deg radial stub whose length lambda_m/4 is
               measured from the middle of the strip/slot crossing. The circular cavity has radius lambda_s/4.
    Both stubs follow the blueprint of vivaldi_hfss.stub_outline(): the stub centre (apex) sits on the strip centre
    line, (w/2)/tan(angle/2) before the strip end, so the stub covers the full strip width, and the fan is rotated
    by the tilt.

Usage
    python feed_compare_hfss.py                 build both cut models (no flare) in one HFSS project
    python feed_compare_hfss.py --solve         build, solve, write the reports and a comparison plot
    python feed_compare_hfss.py --preview       just draw both outlines with matplotlib, does not open HFSS
    python feed_compare_hfss.py --full ...      same, but with the exponential flare (whole antenna, slower)
    python feed_compare_hfss.py --stub-angles 60 75 90 105 120 [--solve] [--preview]
                                                sweep of the radial-stub opening angle, one HFSS design per feed and
                                                angle (project Vivaldi_feed_stub_sweep). Only the angle changes:
                                                current feed  radius R_STUB from the apex and tilt STUB_TILT kept
                                                stepped feed  lambda_m/4 from the strip/slot crossing kept, and the feed
                                                              offset is the one needed by the widest angle, so the
                                                              microstrip does not move between the angles
                                                Angles where the stub hits the cavity / slot / board end are skipped.
    python feed_compare_hfss.py --cav-radii [R1 R2 ...] [--solve] [--preview]
                                                sweep of the circular cavity radius in mm (project
                                                Vivaldi_feed_cavity_sweep). Without values: CAV_FACTORS x lambda_s/4,
                                                lambda_s at f0s of sizing.py. The back of the cavity
                                                stays at X_CAV and everything behind it (feed, stub, slot, port)
                                                moves with its front edge, so the feed -> cavity distance is kept:
                                                current feed  FEED_OFFSET as in vivaldi_hfss.py
                                                stepped feed  the offset needed by the largest radius that is kept
                                                Radii where the stub hits the cavity are skipped.
    python feed_compare_hfss.py --zt-values 60 70 80 87.3 [--solve] [--preview]
                                                sweep of the Chebyshev target impedance ZT in ohm, stepped feed only
                                                (project Vivaldi_feed_zt_sweep). Each ZT gets its own transformer
                                                (N, W1..Wn, L1..Ln) and stub from sizing.size(), all the other inputs
                                                are those of sizing.py. The feed offset is the one needed by the
                                                worst ZT that is kept. ZTs whose geometry does not fit are skipped.
    --stub-tilt DEG                             stub axis (from +y towards +x) used by BOTH feeds (default STUB_TILT)
    --non-graphical                             AEDT without any window (batch), works with all of the above

Cut model (default, much faster): the board stops L_OUT mm after the microstrip and the slotline runs straight
to the board end, where it is terminated by a second lumped port with the slotline impedance Zos. This gives a
2-port that only contains the transition. Outputs are only the scattering parameters:
    S11      how well the feed is matched at the 50-ohm connector
    S21      how much power actually gets into the slotline (what would feed the flare)
(the full S matrix is also exported as a Touchstone file per design)

Layout: all dimensions in mm, same axes as vivaldi_hfss.py (slot along +x, microstrip along y, port at -y).

Important notes
- Be sure to be on EPFL's VPN before running the scripts! Otherwise the program crashes
- Same Python recommendation as vivaldi_hfss.py (3.12)
"""

# --------------------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------------------

import argparse
import contextlib
import io
import math
import os
import runpy

import vivaldi_hfss as V        # current design: dimensions and outlines are taken from there

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------------------
# Parameters of the comparison
# --------------------------------------------------------------------------------------
L_OUT = 15.0                # cut model: board end (and slot port) this far past the microstrip centre line
STUB_TILT = V.STUB_TILT     # stub axis rotated from +y towards +x, degrees. The SAME for both feeds, so they are
                            # compared with the same stub direction (--stub-tilt overrides it for both)
STUB_ANGLE_NEW = 90.0      # stepped feed: stub opening angle, degrees (90 on the drawing)
FEED_OFFSET_NEW = None      # stepped feed: cavity edge -> microstrip centre line. None = smallest value that
                            # keeps the stub STUB_CLEARANCE away from the cavity (computed automatically)
N_STUB = 24                 # segments of the stub arc

PROJECT = "Vivaldi_feed_compare"
PROJECT_SWEEP = "Vivaldi_feed_stub_sweep"   # --stub-angles: separate project, one design per (feed, angle)
PROJECT_CAV_SWEEP = "Vivaldi_feed_cavity_sweep"     # --cav-radii: one design per (feed, cavity radius)
PROJECT_ZT_SWEEP = "Vivaldi_feed_zt_sweep"          # --zt-values: one stepped design per Chebyshev target ZT

# Default cavity radii of --cav-radii, as multiples of lambda_s/4 at the slotline frequency f0s of sizing.py
# (sqrt(2*7) = 3.74 GHz by default). A cavity of radius lambda_s/4 is "quarter-wave" at f / factor, so 0.6 ... 1.4 puts that
# frequency at ~6.2 ... 2.7 GHz, i.e. it scans the 2-7 GHz band around the centre (the current design, R = 9.5 mm,
# is about 0.64 lambda_s/4)
CAV_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.4]


# --------------------------------------------------------------------------------------
# Values from code_python/sizing.py (SI units there, converted to mm here). All its inputs (f0s, f0m, fmin, eps_r,
# h, Ws, Z0, Gamma_max, ZT) are set in cell 2 of sizing.py, --zt-values only overrides ZT.
# --------------------------------------------------------------------------------------
def load_sizing():
    with contextlib.redirect_stdout(io.StringIO()):     # sizing.py prints its summary when it runs
        return runpy.run_path(os.path.join(HERE, "code_python", "sizing.py"))


S = load_sizing()
ER, H = S["eps_r"], S["h"] * 1e3


def stepped_dims(zt=None):
    """Dimensions of the stepped feed in mm, from sizing.size(). zt = None: the ZT set in sizing.py."""
    if zt is None:
        r = S["res"]
    else:
        r = S["size"](S["f0s"], S["f0m"], S["fmin"], S["eps_r"], S["h"], S["Ws"], S["Z0"], S["Gamma_max"], ZT=zt)
    return dict(sizing=r,
                w_slot=r["Ws"] * 1e3,                       # slotline width
                d_cav=r["D_cav"] * 1e3,                     # cavity diameter 2 * lambda_s / 4
                r_stub=r["R_stub"] * 1e3,                   # stub length lambda_m / 4, from the strip/slot crossing
                w_50=r["W50"] * 1e3,                        # 50-ohm feed line between the port and section 1
                w_sect=[w * 1e3 for w in r["Wn"]],          # W1 (next to 50 ohm) ... Wn (crosses the slot)
                l_sect=[l * 1e3 for l in r["Ln"]],
                w_cross=r["Wm"] * 1e3)                      # strip crossing the slot (Wn, or 50 ohm if N = 0)


DIMS = stepped_dims()
D_CAV_NEW = DIMS["d_cav"]                       # cavity diameter of the stepped feed with the ZT of sizing.py


def slot_impedance(w_slot_mm):
    # Slotline impedance (Janaswamy & Schaubert, slot_line_design.py) at the slotline frequency f0s of sizing.py
    with contextlib.redirect_stdout(io.StringIO()):
        return S["slot_line_design"].slotline_z0s(w_slot_mm * 1e-3, S["h"], S["eps_r"], S["f0s"])


# --------------------------------------------------------------------------------------
# Geometry helpers (shared by both designs)
# --------------------------------------------------------------------------------------
def stub_outline(x_feed, w_strip, radius, angle, tilt, n, y_end=V.MS_OVERSHOOT):
    """Blueprint of vivaldi_hfss.stub_outline() with its parameters as arguments: radial stub fanning towards +y,
    rotated by `tilt` towards +x. Its centre (apex) sits on the strip centre line, (w/2)/tan(angle/2) before the
    strip end y_end, so the stub overlaps the strip over its full width. `radius` is measured from the apex."""
    half = math.radians(angle / 2.0)
    t = math.radians(tilt)
    apex = [x_feed, y_end - (w_strip / 2.0) / math.tan(half)]
    pts = [apex]
    for i in range(n + 1):
        a = t - half + 2.0 * half * i / n           # angle measured from the +y axis
        pts.append([apex[0] + radius * math.sin(a), apex[1] + radius * math.cos(a)])
    return pts


def radius_from_crossing(w_strip, length, angle, tilt, y_end=V.MS_OVERSHOOT):
    """Arc radius (from the apex of stub_outline) that puts the arc point on the stub axis `length` away from the
    middle of the strip/slot crossing (x_feed, 0).
    SIDE NOTE: the stub length lambda_m/4 is measured from the middle of the strip/slot crossing, as in the papers.
    This is a definition we may have to change later (e.g. from the apex, like R_STUB in vivaldi_hfss.py)."""
    y_a = y_end - (w_strip / 2.0) / math.tan(math.radians(angle / 2.0))    # apex, above the slot centre
    t = math.radians(tilt)
    return -y_a * math.cos(t) + math.sqrt(length**2 - (y_a * math.sin(t))**2)


def taper_half_width(x, x_throat, w_slot):
    # Same exponential flare as vivaldi_hfss.py, but for any throat position / slot width
    x1, y1 = x_throat, w_slot / 2.0
    x2, y2 = V.L_BOARD, V.W_APERTURE / 2.0
    e1, e2 = math.exp(V.R_TAPER * x1), math.exp(V.R_TAPER * x2)
    return (y2 - y1) / (e2 - e1) * math.exp(V.R_TAPER * x) + (y1 * e2 - y2 * e1) / (e2 - e1)


def flare_outline(x_throat, w_slot):
    xs = [x_throat + (V.L_BOARD - x_throat) * i / (V.N_TAPER - 1) for i in range(V.N_TAPER)]
    return [[x, taper_half_width(x, x_throat, w_slot)] for x in xs] + \
           [[x, -taper_half_width(x, x_throat, w_slot)] for x in reversed(xs)]


def stub_gaps(stub, y_strip_end, x_cav_c, d_cav, slot_half):
    """Blueprint of vivaldi_hfss.stub_clearance(): smallest gaps between the stub (beyond the strip end) and the
    cavity / the slot. slot_half(x) gives the half-width of the slot opening at x."""
    apex, arc = stub[0], stub[1:]
    gap_cav = gap_slot = float("inf")
    for px, py in arc:
        for k in range(1, 41):
            x = apex[0] + (px - apex[0]) * k / 40.0
            y = apex[1] + (py - apex[1]) * k / 40.0
            if y <= y_strip_end:
                continue                                # still inside the strip
            gap_cav = min(gap_cav, math.hypot(x - x_cav_c, y) - d_cav / 2.0)
            if x >= x_cav_c:
                gap_slot = min(gap_slot, abs(y) - slot_half(x))
    return gap_cav, gap_slot


# --------------------------------------------------------------------------------------
# The two designs
# --------------------------------------------------------------------------------------
def current_stub(angle, tilt):
    """Stub of vivaldi_hfss.py (radius R_STUB from the apex) with any opening angle and tilt.
    angle = V.A_STUB, tilt = V.STUB_TILT gives V.stub_outline()."""
    return stub_outline(V.X_FEED, V.W_MS_X, V.R_STUB, angle, tilt, V.N_STUB)


def _shift(poly, dx):
    return [[x + dx, y] for x, y in poly]


def design_current(full, angle=None, tilt=STUB_TILT, d_cav=None, tag=""):
    """Feed of vivaldi_hfss.py, unchanged apart from the (optional) stub angle / tilt / cavity diameter.
    A different cavity keeps its back at X_CAV; the feed, stub and slot move with its front edge."""
    angle = V.A_STUB if angle is None else angle
    d_cav = V.D_CAV if d_cav is None else d_cav
    dx = d_cav - V.D_CAV
    d = dict(name="Feed_current", family="current", stub_angle=angle, stub_tilt=tilt, w_slot=V.W_SLOT, d_cav=d_cav,
             x_cav=V.X_CAV, x_feed=V.X_FEED + dx, x_throat=V.X_THROAT + dx,
             metal=[_shift(V.feed_outline(), dx), _shift(current_stub(angle, tilt), dx)],
             y_strip_end=V.MS_OVERSHOOT, w_cross=V.W_MS_X, w_port=V.W_MS)
    return _finish(d, full, tag)


def stepped_strip(x_feed, y_mouth, y_end, dims):
    """Staircase polygon: 50-ohm line from the board edge, then sections 1..n, section n ending at y_mouth (far
    slot edge), then an overshoot of width Wn up to y_end (same overshoot as the current feed)."""
    y = y_mouth - sum(dims["l_sect"])               # bottom of section 1
    right = [[x_feed + dims["w_50"] / 2, -V.W_BOARD / 2], [x_feed + dims["w_50"] / 2, y]]
    for w, l in zip(dims["w_sect"], dims["l_sect"]):
        right += [[x_feed + w / 2, y], [x_feed + w / 2, y + l]]
        y += l
    right[-1][1] = max(y_end, y)                    # overshoot past the slot, same width as section n
    left = [[2 * x_feed - px, py] for px, py in reversed(right)]
    return right + left


def _stepped_stub(offset, angle, tilt, d_cav, dims):
    x_feed = V.X_CAV + d_cav + offset
    radius = radius_from_crossing(dims["w_cross"], dims["r_stub"], angle, tilt)
    return x_feed, stub_outline(x_feed, dims["w_cross"], radius, angle, tilt, N_STUB)


def stepped_min_offset(angle=STUB_ANGLE_NEW, tilt=STUB_TILT, d_cav=None, zt=None):
    """Smallest cavity edge -> microstrip distance that keeps the stub STUB_CLEARANCE away from the cavity."""
    dims = stepped_dims(zt)
    d_cav = dims["d_cav"] if d_cav is None else d_cav
    offset = dims["w_cross"] / 2.0 + 0.5
    while True:
        x_feed, stub = _stepped_stub(offset, angle, tilt, d_cav, dims)
        gap, _ = stub_gaps(stub, V.MS_OVERSHOOT, V.X_CAV + d_cav / 2, d_cav, lambda x: dims["w_slot"] / 2)
        if gap >= V.STUB_CLEARANCE:
            return offset
        offset = round(offset + 0.1, 3)


def design_stepped(full, angle=None, offset=None, tilt=STUB_TILT, d_cav=None, zt=None, tag=""):
    """Feed of Schéma_stripline_slotline.pdf with the dimensions of sizing.py (stub tilted like the current feed).
    zt = None: the ZT set in sizing.py, otherwise the Chebyshev target of this design (--zt-values)."""
    dims = stepped_dims(zt)
    angle = STUB_ANGLE_NEW if angle is None else angle
    d_cav = dims["d_cav"] if d_cav is None else d_cav
    y_mouth = dims["w_slot"] / 2.0                   # section n ends at the far slot edge, then the overshoot
    if offset is None:
        offset = FEED_OFFSET_NEW if FEED_OFFSET_NEW is not None else stepped_min_offset(angle, tilt, d_cav, zt)
    x_feed, stub = _stepped_stub(offset, angle, tilt, d_cav, dims)
    # keep the same "throat - feed" distance as the current design
    d = dict(name="Feed_stepped", family="stepped", stub_angle=angle, stub_tilt=tilt, w_slot=dims["w_slot"],
             d_cav=d_cav,
             x_cav=V.X_CAV, x_feed=x_feed, x_throat=x_feed + (V.X_THROAT - V.X_FEED),
             metal=[stepped_strip(x_feed, y_mouth, V.MS_OVERSHOOT, dims), stub], y_strip_end=V.MS_OVERSHOOT,
             w_cross=dims["w_cross"], feed_offset=offset, w_port=dims["w_50"],
             zt=zt, dims=dims, l_transformer=sum(dims["l_sect"]))
    return _finish(d, full, tag)


# What each sweep changes: design keyword, name tag, legend label, plot title
SWEEPS = {
    "angle":  dict(kw=lambda v: {"angle": v}, tag="A", label="{:g} deg", title="radial stub angle",
                   project=PROJECT_SWEEP, file="feed_stub_sweep"),
    "radius": dict(kw=lambda v: {"d_cav": 2.0 * v}, tag="R", label="R = {:g} mm", title="cavity radius",
                   project=PROJECT_CAV_SWEEP, file="feed_cavity_sweep"),
    "zt":     dict(kw=lambda v: {"zt": v}, tag="Z", label="ZT = {:g} ohm", title="Chebyshev target ZT",
                   project=PROJECT_ZT_SWEEP, file="feed_zt_sweep"),
}


def sweep_designs(param, values, full, families=("current", "stepped"), tilt=STUB_TILT):
    """One design per (feed, value of `param`), everything else fixed (same stub tilt for every design).
    Values whose geometry collides with something are skipped."""
    s = SWEEPS[param]

    def tagged(d, v):
        d["sweep_param"], d["sweep_value"], d["sweep_label"] = param, v, s["label"].format(v)
        return d

    def tag(v):
        return f"_{s['tag']}{v:g}".replace(".", "p")

    designs = []
    if "current" in families and param != "zt":     # the current feed does not depend on ZT
        designs += [tagged(design_current(full, tilt=tilt, tag=tag(v), **s["kw"](v)), v) for v in values]
    if "stepped" in families:
        offset = FEED_OFFSET_NEW
        if offset is None:      # same microstrip -> cavity distance for every value, set by the worst kept value
            ok = [v for v in values if not design_problems(design_stepped(full, tilt=tilt, **s["kw"](v)))] or values
            offset = max(stepped_min_offset(tilt=tilt, **s["kw"](v)) for v in ok)
        designs += [tagged(design_stepped(full, offset=offset, tilt=tilt, tag=tag(v), **s["kw"](v)), v)
                    for v in values]
    kept = []
    for d in designs:
        problems = design_problems(d)
        if problems:
            print(f"[skipped] {d['name']}: " + "; ".join(problems))
        else:
            kept.append(d)
    assert kept, f"No {s['title']} of the sweep gives a valid geometry."
    return kept


def _finish(d, full, tag=""):
    d["x_cav_c"] = d["x_cav"] + d["d_cav"] / 2.0
    d["full"] = full
    d["x_end"] = V.L_BOARD if full else d["x_feed"] + L_OUT
    d["z_slot"] = slot_impedance(d["w_slot"])
    if full:
        d["slot_half"] = lambda x: (taper_half_width(x, d["x_throat"], d["w_slot"]) if x > d["x_throat"]
                                    else d["w_slot"] / 2.0)
    else:
        d["slot_half"] = lambda x: d["w_slot"] / 2.0
    if not full:
        d["name"] += "_cut"
    d["name"] += tag                                 # sweep: one design name per value, e.g. ..._A67p5, ..._R11p9
    return d


def design_problems(d):
    problems = []
    gap_cav, gap_slot = stub_gaps(d["metal"][1], d["y_strip_end"], d["x_cav_c"], d["d_cav"], d["slot_half"])
    if gap_cav < V.STUB_CLEARANCE - 1e-9:
        problems.append(f"stub is {gap_cav:.2f} mm from the cavity")
    if gap_slot < 0.5 - 1e-6:                       # same limit as vivaldi_hfss.check_parameters()
        problems.append(f"stub is {gap_slot:.2f} mm from the slot / flare")
    if "l_transformer" in d and d["l_transformer"] >= V.W_BOARD / 2.0 + d["w_slot"] / 2.0:
        problems.append(f"the {len(d['dims']['l_sect'])}-section transformer ({d['l_transformer']:.1f} mm) "
                        "is longer than half the board")
    xs = [p[0] for poly in d["metal"] for p in poly]
    if max(xs) >= d["x_end"] - 1.0:
        problems.append("stub runs past the end of the board (raise L_OUT)")
    if min(p[0] for p in d["metal"][0]) <= d["x_cav"] + d["d_cav"]:
        problems.append("microstrip runs over the cavity")
    if d["full"] and d["x_throat"] >= V.L_BOARD - 20.0:
        problems.append("almost no flare left on the board")
    return problems


def check_design(d):
    problems = design_problems(d)
    assert not problems, f"{d['name']}: " + "; ".join(problems) + "."


def check_parameters(designs):
    if abs(ER - V.EPS_R) > 1e-9 or abs(H - V.T_SUB) > 1e-9:
        print(f"[warning] sizing.py (er = {ER}, h = {H:g} mm) and vivaldi_hfss.py (er = {V.EPS_R}, h = {V.T_SUB} mm) "
              "use different substrates: the HFSS board uses the values of vivaldi_hfss.py")
    for d in designs:
        check_design(d)
        if "l_transformer" in d:
            lead = V.W_BOARD / 2.0 - d["l_transformer"] + d["w_slot"] / 2.0
            if lead < 2.0:
                print(f"[warning] {d['name']}: only {lead:.2f} mm of 50-ohm line between the port and the transformer")


def describe(designs):
    r = S["res"]
    print(f"sizing.py: er = {ER}, h = {H:g} mm, f0s = {S['f0s'] * 1e-9:.3f} GHz, f0m = {S['f0m'] * 1e-9:.3f} GHz, "
          f"slot {DIMS['w_slot']:g} mm: Zos = {r['Z0s']:.1f} ohm, n = {r['n']:.3f}, n^2 Zos = {r['Z_n2']:.1f} ohm")
    seen = set()
    for d in designs:                                # one block per transformer (per ZT)
        if d["family"] != "stepped" or d["zt"] in seen:
            continue
        seen.add(d["zt"])
        m = d["dims"]
        s = m["sizing"]
        print(f"  stepped feed, ZT = {s['ZT']:.1f} ohm: N = {s['N']}, crossing strip Z0m = {s['Z0m']:.1f} ohm "
              f"(W = {m['w_cross']:.3f} mm), junction |Gamma| (ideal stubs) = {abs(s['gamma_junction']):.3f}")
        print(f"    cavity diameter 2*lambda_s/4 = {m['d_cav']:.2f} mm, stub lambda_m/4 = {m['r_stub']:.2f} mm "
              f"(from the strip/slot crossing), 50-ohm width = {m['w_50']:.3f} mm")
        for i, (z, w, l) in enumerate(zip(s["Zn"], m["w_sect"], m["l_sect"]), 1):
            print(f"    section {i}: Z = {z:6.2f} ohm   W = {w:.3f} mm   L = {l:.3f} mm")
    for d in designs:
        extra = f", feed offset {d['feed_offset']:.2f} mm" if "feed_offset" in d else ""
        print(f"{d['name']}: slot {d['w_slot']} mm (Zos = {d['z_slot']:.1f} ohm), cavity R = {d['d_cav'] / 2:.2f} mm, "
              f"x_feed = {d['x_feed']:.2f} mm, stub angle {d['stub_angle']:g} deg, tilt {d['stub_tilt']:g} deg, "
              f"board x = 0..{d['x_end']:.1f} mm{extra}")


# --------------------------------------------------------------------------------------
# Matplotlib preview
# --------------------------------------------------------------------------------------
def preview(designs, path="feed_compare_preview.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    # Stub-angle sweep: one panel per feed with the stubs of all angles drawn as outlines on it.
    # Cavity sweep: one panel per (feed, radius), since the whole feed moves with the cavity.
    families = {}
    for d in designs:
        families.setdefault(d["family"], []).append(d)
    # ZT sweep: same as the cavity sweep, the whole strip (transformer + stub) changes with ZT.
    param = designs[0].get("sweep_param")
    per_design = param in ("radius", "zt")
    if per_design:
        panels = [(r, [d]) for r, group in enumerate(families.values()) for d in group]
        ncol = max(len(g) for g in families.values())
        fig, axes = plt.subplots(len(families), ncol, figsize=(4.5 * ncol, 6.5 * len(families)), squeeze=False)
        for r, group in enumerate(families.values()):
            for k in range(len(group), ncol):
                axes[r][k].axis("off")
        cols = {}
        axes_list = []
        for r, group in panels:
            axes_list.append(axes[r][cols.get(r, 0)])
            cols[r] = cols.get(r, 0) + 1
        panels = [g for _, g in panels]
    else:
        panels = list(families.values())
        fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7), squeeze=False)
        axes_list = list(axes[0])
    for ax, group in zip(axes_list, panels):
        d = group[0]
        sweep = len(group) > 1
        ax.add_patch(Rectangle((0, -V.W_BOARD / 2), d["x_end"], V.W_BOARD, fc="#c9a25a", ec="k",
                               label="ground metal (top)"))
        slot = dict(fc="white", ec="k", lw=0.6)
        ax.add_patch(Circle((d["x_cav_c"], 0), d["d_cav"] / 2, **slot))
        x_slot_end = d["x_throat"] if d["full"] else d["x_end"]
        ax.add_patch(Rectangle((d["x_cav_c"], -d["w_slot"] / 2), x_slot_end - d["x_cav_c"], d["w_slot"],
                               fc="white", ec="none"))
        if d["full"]:
            ax.add_patch(Polygon(flare_outline(d["x_throat"], d["w_slot"]), **slot))
        else:
            ax.plot([d["x_end"]], [0], "g<", ms=10, label=f"slot port ({d['z_slot']:.0f} ohm)")
        for i, poly in enumerate(d["metal"][:1] if sweep else d["metal"]):
            ax.add_patch(Polygon(poly, fc="#1f77b4", ec="none", alpha=0.6,
                                 label="microstrip + stub (bottom)" if i == 0 else None))
        if sweep:
            cmap = plt.get_cmap("viridis")
            for k, g in enumerate(group):
                ax.add_patch(Polygon(g["metal"][1], fc="none", ec=cmap(k / max(len(group) - 1, 1)), lw=1.2,
                                     label=f"stub {g['stub_angle']:g} deg"))
        ax.plot([d["x_feed"]], [-V.W_BOARD / 2], "rv", ms=10, label="50-ohm port")
        x_max = max(g["x_end"] for g in designs) if per_design else d["x_end"]   # same scale everywhere
        ax.set_xlim(-5, x_max + 5)
        ax.set_ylim(-V.W_BOARD / 2 - 5, V.W_BOARD / 2 + 5)
        ax.set_aspect("equal")
        if sweep:
            ax.set_title(f"Feed_{d['family']}: stub angle sweep")
        elif per_design:
            what = "cavity " if param == "radius" else ""
            ax.set_title(f"Feed_{d['family']}: {what}{d['sweep_label']}", fontsize=10)
        else:
            ax.set_title(d["name"])
        ax.set_xlabel("x [mm]  (radiation ->)")
        ax.set_ylabel("y [mm]")
        if not per_design or ax is axes_list[0]:
            ax.legend(loc="upper left", fontsize=7 if per_design else 8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Preview written to {path}")


# --------------------------------------------------------------------------------------
# HFSS model
# --------------------------------------------------------------------------------------
def build_design(hfss, d):
    hfss.modeler.model_units = "mm"
    m = hfss.modeler

    def polygon(xy, z, name):
        return m.create_polyline([[x, y, z] for x, y in xy], cover_surface=True, close_surface=True, name=name)

    # ---- substrate (the material lives in the project, so only create it once) -------
    if not hfss.materials.exists_material("Substrate_FR4"):
        mat = hfss.materials.add_material("Substrate_FR4")
        mat.permittivity = V.EPS_R
        mat.dielectric_loss_tangent = V.TAN_D
    x_end = d["x_end"]
    m.create_box([0, -V.W_BOARD / 2, 0], [x_end, V.W_BOARD, V.T_SUB], name="Substrate", material="Substrate_FR4")

    # ---- top metal: ground minus (cavity + slotline [+ flare]) -----------------------
    ground = m.create_rectangle("XY", [0, -V.W_BOARD / 2, V.T_SUB], [x_end, V.W_BOARD], name="Ground")
    cavity = m.create_circle("XY", [d["x_cav_c"], 0, V.T_SUB], d["d_cav"] / 2, name="Cavity")
    x_slot_end = d["x_throat"] if d["full"] else x_end
    slotline = m.create_rectangle("XY", [d["x_cav_c"], -d["w_slot"] / 2, V.T_SUB],
                                  [x_slot_end - d["x_cav_c"], d["w_slot"]], name="Slotline")
    openings = [cavity, slotline]
    if d["full"]:
        openings.append(polygon(flare_outline(d["x_throat"], d["w_slot"]), V.T_SUB, "Flare"))
    m.unite(openings)
    m.subtract(ground, cavity, keep_originals=False)

    # ---- bottom metal: microstrip + stub -----------------------------------------------
    parts = [polygon(poly, 0, f"Feed{i}") for i, poly in enumerate(d["metal"])]
    m.unite(parts)
    strip = parts[0]
    ground.color, strip.color = (200, 160, 60), (30, 110, 180)
    if V.USE_COPPER:
        hfss.assign_finite_conductivity([ground.name, strip.name], material="copper", name="Metal")
    else:
        hfss.assign_perfecte_to_sheets([ground.name, strip.name], name="Metal")

    # ---- port 1: 50-ohm lumped port at the board edge (strip z = 0 -> ground z = h) ----
    y_edge = -V.W_BOARD / 2
    x0, x1 = d["x_feed"] - d["w_port"] / 2, d["x_feed"] + d["w_port"] / 2
    p1 = m.create_polyline([[x0, y_edge, 0], [x1, y_edge, 0], [x1, y_edge, V.T_SUB], [x0, y_edge, V.T_SUB]],
                           cover_surface=True, close_surface=True, name="PortSheet1")
    hfss.lumped_port(assignment=p1.name, create_port_sheet=False,
                     integration_line=[[d["x_feed"], y_edge, 0], [d["x_feed"], y_edge, V.T_SUB]],
                     impedance=50, name="P1", renormalize=True)

    # ---- port 2 (cut model only): across the slot gap at the board end, Zos ----------
    if not d["full"]:
        w = d["w_slot"]
        p2 = m.create_rectangle("XY", [x_end - w, -w / 2, V.T_SUB], [w, w], name="PortSheet2")
        hfss.lumped_port(assignment=p2.name, create_port_sheet=False,
                         integration_line=[[x_end - w / 2, -w / 2, V.T_SUB], [x_end - w / 2, w / 2, V.T_SUB]],
                         impedance=round(d["z_slot"], 2), name="P2", renormalize=True)

    # ---- radiation boundary and analysis (same settings as vivaldi_hfss.py) -----------
    hfss.create_open_region(frequency=f"{V.F_LO}GHz", boundary="Radiation")
    setup = hfss.create_setup("Setup1", Frequency=f"{V.F_HI}GHz", MaximumPasses=V.MAX_PASSES,
                              MaxDeltaS=V.MAX_DELTA_S, MinimumConvergedPasses=2)
    try:
        ok = setup.enable_adaptive_setup_broadband(f"{V.F_LO}GHz", f"{V.F_HI}GHz", V.MAX_PASSES, V.MAX_DELTA_S)
    except Exception as err:                                   # noqa: BLE001
        ok = False
        print(f"[warning] broadband adaptive not set: {err}")
    if not ok:
        print(f"[warning] falling back to single-frequency adaptive meshing at {V.F_HI} GHz")
    hfss.create_linear_count_sweep(setup.name, "GHz", V.F_LO - 1.0, V.F_HI + 1.0,
                                   num_of_freq_points=V.SWEEP_POINTS, name="Sweep", sweep_type="Interpolating",
                                   save_fields=False)
    m.fit_all()
    return setup.name


def solve_design(hfss, d, setup_name):
    """Solve, add the reports to the design, export a Touchstone file and return the curves."""
    hfss.analyze(setup=setup_name)
    post = hfss.post
    sweep = f"{setup_name} : Sweep"
    out_dir = os.path.dirname(hfss.project_file)
    exprs = ["dB(S(P1,P1))"] + ([] if d["full"] else ["dB(S(P2,P1))"])     # only S11 and S21
    try:
        post.create_report(exprs, sweep, plot_name="S-parameters")
    except Exception as err:                                   # noqa: BLE001
        print(f"[failed] report S-parameters: {err}")
    try:
        hfss.export_touchstone(setup_name, "Sweep", os.path.join(out_dir, f"{d['name']}.s{1 if d['full'] else 2}p"))
    except Exception as err:                                   # noqa: BLE001
        print(f"[failed] Touchstone: {err}")

    curves = {}
    try:
        data = post.get_solution_data(expressions=exprs, setup_sweep_name=sweep)
        for e in exprs:
            curves[e] = data.get_expression_data(e, formula="real")
    except Exception as err:                                   # noqa: BLE001
        print(f"[failed] reading results of {d['name']}: {err}")
    return curves


def compare_plot(results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, c in results.items():
        if "dB(S(P1,P1))" not in c:
            continue
        (line,) = ax.plot(*c["dB(S(P1,P1))"], label=f"{name}  S11")
        if "dB(S(P2,P1))" in c:
            ax.plot(*c["dB(S(P2,P1))"], "--", color=line.get_color(), label=f"{name}  S21")
    ax.axhline(-10, color="k", lw=0.8, ls="--")
    ax.set_ylabel("|S| [dB]")
    ax.axvspan(V.F_LO, V.F_HI, color="0.9", zorder=0)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
    ax.set_xlabel("Frequency [GHz]")
    path = os.path.join(out_dir, "feed_compare.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Comparison plot written to {path}")


def sweep_plot(results, designs, out_dir):
    """Sweep (stub angle or cavity radius): one column per feed, one colour per value, rows S11 and S21."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = SWEEPS[designs[0]["sweep_param"]]
    families = list(dict.fromkeys(d["family"] for d in designs))
    rows = [("dB(S(P1,P1))", "|S11| [dB]")]
    if not designs[0]["full"]:
        rows += [("dB(S(P2,P1))", "|S21| [dB]")]
    fig, axes = plt.subplots(len(rows), len(families), figsize=(7 * len(families), 3.2 * len(rows)),
                             sharex=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    for j, fam in enumerate(families):
        group = sorted((d for d in designs if d["family"] == fam), key=lambda d: d["sweep_value"])
        for k, d in enumerate(group):
            c = results.get(d["name"], {})
            for i, (expr, _) in enumerate(rows):
                if expr in c:
                    axes[i][j].plot(*c[expr], color=cmap(k / max(len(group) - 1, 1)), label=d["sweep_label"])
        axes[0][j].set_title(f"Feed_{fam}: {s['title']} sweep")
        axes[0][j].axhline(-10, color="k", lw=0.8, ls="--")
        for i, (_, label) in enumerate(rows):
            ax = axes[i][j]
            ax.set_ylabel(label)
            ax.axvspan(V.F_LO, V.F_HI, color="0.9", zorder=0)
            ax.grid(True, alpha=0.4)
        axes[0][j].legend(fontsize=8, ncol=2)
        axes[-1][j].set_xlabel("Frequency [GHz]")
    path = os.path.join(out_dir, f"{s['file']}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Sweep plot written to {path}")


def sweep_summary(results, designs):
    """Per design: worst |S11| in F_LO..F_HI, fraction of the band below -10 dB, mean |S21|."""
    print(f"\n{'design':32s} {'worst S11':>10s} {'S11<-10dB':>10s} {'mean S21':>9s}   (band {V.F_LO}-{V.F_HI} GHz)")
    for d in designs:
        c = results.get(d["name"], {})
        if "dB(S(P1,P1))" not in c:
            print(f"{d['name']:32s}   no results")
            continue
        band = [(f, s) for f, s in zip(*c["dB(S(P1,P1))"]) if V.F_LO <= f <= V.F_HI]
        s11 = [s for _, s in band]
        line = f"{d['name']:32s} {max(s11):8.1f}dB {100 * sum(s < -10 for s in s11) / len(s11):9.0f}%"
        if "dB(S(P2,P1))" in c:
            s21 = [s for f, s in zip(*c["dB(S(P2,P1))"]) if V.F_LO <= f <= V.F_HI]
            line += f" {sum(s21) / len(s21):7.2f}dB"
        print(line)


def build_all(designs, solve=False, non_graphical=False, version=None, project=PROJECT, sweep=False):
    from ansys.aedt.core import Hfss

    hfss = None
    results = {}
    for d in designs:
        if hfss is None:
            hfss = Hfss(project=project, design=d["name"], solution_type="Modal", version=version,
                        non_graphical=non_graphical, new_desktop=True)
        else:
            hfss.insert_design(d["name"])          # same project, the app now points to the new design
        setup_name = build_design(hfss, d)
        hfss.save_project()
        if solve:
            results[d["name"]] = solve_design(hfss, d, setup_name)
            hfss.save_project()
    if solve:
        out_dir = os.path.dirname(hfss.project_file)
        if sweep:
            sweep_plot(results, designs, out_dir)
            sweep_summary(results, designs)
        else:
            compare_plot(results, out_dir)
    print(f"Project saved to {hfss.project_file}")
    return hfss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="draw both outlines only, without HFSS")
    ap.add_argument("--solve", action="store_true", help="run the simulations after building")
    ap.add_argument("--full", action="store_true", help="include the flare (whole antenna) instead of the cut model")
    ap.add_argument("--only", choices=["current", "stepped"], help="build only one of the two designs")
    ap.add_argument("--stub-angles", type=float, nargs="+", metavar="DEG",
                    help="sweep the radial stub opening angle (degrees), e.g. --stub-angles 60 75 90 105 120")
    ap.add_argument("--cav-radii", type=float, nargs="*", metavar="MM",
                    help="sweep the cavity radius (mm); without values: CAV_FACTORS x lambda_s/4")
    ap.add_argument("--zt-values", type=float, nargs="+", metavar="OHM",
                    help="sweep the Chebyshev target ZT of the stepped feed (ohm), e.g. --zt-values 60 70 80 87.3")
    ap.add_argument("--stub-tilt", type=float, default=STUB_TILT, metavar="DEG",
                    help=f"stub axis from +y towards +x, used by both feeds (default {STUB_TILT:g})")
    ap.add_argument("--non-graphical", action="store_true", help="run HFSS without the GUI")
    ap.add_argument("--version", default=None, help='AEDT version, e.g. "2025.1" (default: newest installed)')
    args = ap.parse_args()

    families = [args.only] if args.only else ["current", "stepped"]
    sweeps = [p for p, on in (("angle", bool(args.stub_angles)), ("radius", args.cav_radii is not None),
                              ("zt", bool(args.zt_values))) if on]
    assert len(sweeps) <= 1, "Sweep only one of: the stub angle, the cavity radius, ZT."
    param = sweeps[0] if sweeps else None
    if param == "zt":
        assert args.only != "current", "The ZT sweep only changes the stepped feed."
        assert all(z > 0 for z in args.zt_values), "ZT values must be positive."
        designs = sweep_designs("zt", sorted(set(args.zt_values)), args.full, ["stepped"], tilt=args.stub_tilt)
    elif param == "angle":
        assert all(0 < a < 180 for a in args.stub_angles), "Stub angles must lie between 0 and 180 degrees."
        designs = sweep_designs("angle", sorted(set(args.stub_angles)), args.full, families, tilt=args.stub_tilt)
    elif param == "radius":
        radii = args.cav_radii or [round(f * D_CAV_NEW / 2.0, 1) for f in CAV_FACTORS]
        assert all(r > 0 for r in radii), "Cavity radii must be positive."
        designs = sweep_designs("radius", sorted(set(radii)), args.full, families, tilt=args.stub_tilt)
    else:
        designs = [design_current(args.full, tilt=args.stub_tilt), design_stepped(args.full, tilt=args.stub_tilt)]
        designs = [d for d in designs if d["family"] in families]
    check_parameters(designs)
    describe(designs)
    if args.preview:
        preview(designs, f"{SWEEPS[param]['file']}_preview.png" if param else "feed_compare_preview.png")
    else:
        app = build_all(designs, solve=args.solve, non_graphical=args.non_graphical, version=args.version,
                        project=SWEEPS[param]["project"] if param else PROJECT, sweep=bool(param))
        if args.non_graphical:
            app.release_desktop()
