# File name: feed_compare_hfss.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg
# File created: 27.11.2026

"""
Goal of this script: build the HFSS models that compare three microstrip feed lines of the Vivaldi antenna.
The script only BUILDS the designs (geometry, ports, radiation boundary, analysis setup and S-parameter sweep):
solve them and plot S11 / S21 in the AEDT GUI.

    "taper"     the initial design, vivaldi_initial_design.py, frozen (INITIAL below): 50-ohm line from the side
                edge of the board, linear width taper, narrow line across the slot. It keeps its own slot (0.25 mm),
                cavity (19 mm), stub (R = 8.5 mm from its apex), feed offset and slot-port impedance, so it does not
                follow sizing.py: it is the starting point the other two are compared with
    "straight"  stepped N-section Chebyshev transformer 50 ohm -> ZT sized by code_python/sizing.py, no bend: port on
                the side edge of the board, sections of widths W1..Wn and lengths L1..Ln
    "bent"      the same Chebyshev transformer with a 90 deg mitered bend in the middle of section BEND_SECTION (the
                feed of vivaldi_final_design.py): port on the back edge of the board (x = 0), narrower footprint

"straight" and "bent" share their slot side (cavity diameter 2 * lambda_s/4, slot width), radial stub (lambda_m/4
from the strip/slot crossing), overshoot past the slot and feed position. The sweeps (--stub-angles, --cav-radii,
--zt-values) only vary those two; the taper reference is added once, unswept.

Parameter sources
- code_python/sizing.py (run by this script, all its inputs are set in its cell 2): substrate permittivity and
  thickness, slot width, cavity diameter, stub length, 50-ohm width, Chebyshev sections, slotline impedance Zos of
  the straight and bent designs. --zt-values only overrides ZT.
- INITIAL below: every dimension of the taper design (copied from vivaldi_initial_design.py).
- The other constants below: board, flare (--full), stub angle / tilt / clearance, metal and mesh settings.

Usage
    python feed_compare_hfss.py                 build the three cut models (no flare) in one HFSS project
    python feed_compare_hfss.py --preview       just draw the outlines with matplotlib, does not open HFSS
    python feed_compare_hfss.py --only straight bent ...
                                                only some of the three feeds, works with all of the above and below
    python feed_compare_hfss.py --full ...      same, but with the exponential flare (whole antenna)
    python feed_compare_hfss.py --stub-angles 60 75 90 105 120 [--preview]
                                                sweep of the radial-stub opening angle, one HFSS design per feed and
                                                angle (project Vivaldi_feed_stub_sweep). Only the angle changes:
                                                lambda_m/4 from the strip/slot crossing is kept, and the feed offset
                                                is the one needed by the worst angle, so the microstrip does not move
                                                between the angles. Angles where the stub hits something are skipped.
    python feed_compare_hfss.py --cav-radii [R1 R2 ...] [--preview]
                                                sweep of the circular cavity radius in mm (project
                                                Vivaldi_feed_cavity_sweep). Without values: CAV_FACTORS x lambda_s/4,
                                                lambda_s at f0s of sizing.py. The back of the cavity stays at X_CAV and
                                                everything behind it (feed, stub, slot, port) moves with its front
                                                edge, so the feed -> cavity distance is kept (the one needed by the
                                                worst radius). Radii where the geometry does not fit are skipped.
    python feed_compare_hfss.py --zt-values 60 70 80 87.3 [--preview]
                                                sweep of the target impedance ZT in ohm (project
                                                Vivaldi_feed_zt_sweep). Each ZT gets its own transformer (N, W1..Wn,
                                                L1..Ln), crossing width and stub from sizing.size(), all the other
                                                inputs are those of sizing.py. ZTs that do not fit are skipped (the
                                                bent feed also needs N >= BEND_SECTION).
    --stub-tilt DEG                             stub axis (from +y towards +x) used by all feeds (default STUB_TILT)
    --non-graphical                             AEDT without any window (batch), works with all of the above

Cut model (default, much faster): the board stops L_OUT mm after the microstrip and the slotline runs straight
to the board end, where it is terminated by a second lumped port with the slotline impedance Zos (a square sheet
across the slot, flush with the board end). This gives a 2-port that only contains the transition, so read
    S11      how well the feed is matched at the 50-ohm connector
    S21      how much power actually gets into the slotline (what would feed the flare)
The three lines do not have the same length from the port to the slot (printed at start-up), so S21 also contains
that difference in FR4 and copper loss.

Layout: all dimensions in mm, slot along +x, the microstrip crosses it along +y (same axes as the other Vivaldi
scripts).

Important notes
- Be sure to be on EPFL's VPN before running the scripts! Otherwise the program crashes
- Use Python 3.12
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

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------------------
# Board, flare, stub, metal and mesh settings (hard-coded). The substrate, the slot, the cavity, the Chebyshev
# transformer and the stub length come from code_python/sizing.py, see load_sizing() below.
# --------------------------------------------------------------------------------------
FAMILIES = ("taper", "straight", "bent")

F_LO, F_HI = 2.0, 7.0     # GHz, band of interest: broadband meshing, S-parameter sweep, radiation box
TAN_D = 0.02                # FR4 loss tangent (permittivity and thickness come from sizing.py)
X_CAV = 10.0                # board back edge -> back of the cavity
W_BOARD = 120.0             # board width (y); the board length (x) is x_feed + L_OUT, or L_BOARD with --full
MS_OVERSHOOT = 1.0          # strip end past the slot centre
CROSS_TO_THROAT = 2.0       # strip crossing -> flare throat (--full only)
STUB_ANGLE = 90.0           # stub opening angle, degrees
STUB_TILT = 25.0            # stub axis rotated from +y towards +x, degrees (--stub-tilt overrides it)
STUB_CLEARANCE = 1.0       # minimum gap between the stub and the cavity
N_STUB = 16                 # segments of the stub arc
USE_COPPER = True           # True: finite-conductivity copper sheets; False: PEC
MAX_PASSES, MAX_DELTA_S = 20, 0.01      # adaptive meshing precision of the setup
SWEEP_POINTS = 701          # points of the interpolating S-parameter sweep

# --full only: the exponential flare of vivaldi_final_design.py (mouth W_APERTURE at x = L_BOARD, opening rate
# R_TAPER in 1/mm, drawn with N_TAPER points per edge)
L_BOARD, W_APERTURE, R_TAPER, N_TAPER = 200.0, 80.0, 0.015, 120

# Cut model: board end (and slot port) this far past the microstrip centre line
L_OUT = 15.0

FEED_OFFSET = None          # cavity edge -> microstrip centre line. None = smallest value that keeps the stub
                            # STUB_CLEARANCE away from the cavity (computed automatically)

# "taper" feed: frozen copy of vivaldi_initial_design.py (the starting point of the study). Nothing of it follows
# sizing.py or the constants above, so it stays the same whatever is changed there: its own slot, cavity, stub
# (radius from the apex, not lambda_m/4 from the crossing), feed offset, strip widths and slot-port impedance.
INITIAL = dict(
    eps_r=4.4, t_sub=0.8, tan_d=0.02,       # FR4 substrate
    w_slot=0.25,                            # slotline width
    d_cav=19.0,                             # circular cavity diameter
    x_cav=10.0,                             # back edge of the board -> back of the cavity
    l_slot=4.0,                             # uniform slotline between the cavity and the flare throat
    feed_offset=2.0,                        # cavity edge -> microstrip centre line
    w_ms=1.53,                              # 50-ohm microstrip width
    w_ms_x=0.35,                            # ~100-ohm width where the strip crosses the slot
    l_ms_taper=25.0,                        # length of the linear 50 -> 100 ohm width taper
    l_ms_narrow=3.0,                        # narrow section before the slot centre, after the taper
    ms_overshoot=1.0,                       # strip past the slot centre before the stub
    r_stub=8.5,                             # radial stub radius, measured from its apex
    a_stub=90.0,                            # stub angle, degrees
    stub_tilt=25.0,                         # stub axis rotated from +y towards +x, degrees
    stub_clearance=1.0,                     # minimum gap between the stub and the cavity
    n_stub=16,                              # segments of the stub arc
    r_taper=0.0481, l_board=153.0, w_aperture=80.0,     # flare (--full only): opening rate 1/mm, board length, mouth
)
F0S_INITIAL = math.sqrt(F_LO * F_HI)       # GHz, slotline design frequency of the initial design: its slot port
                                            # impedance Zos is taken at this frequency (sizing.py uses another f0s)

# "bent" feed (vivaldi_final_design.py)
BEND_SECTION = 3            # Chebyshev section (1 = 50-ohm side) whose middle holds the 90 deg mitered bend

PROJECT = "Vivaldi_feed_compare"
PROJECT_SWEEP = "Vivaldi_feed_stub_sweep"   # --stub-angles: separate project, one design per (feed, angle)
PROJECT_CAV_SWEEP = "Vivaldi_feed_cavity_sweep"     # --cav-radii: one design per (feed, cavity radius)
PROJECT_ZT_SWEEP = "Vivaldi_feed_zt_sweep"          # --zt-values: one design per (feed, target ZT)

# Default cavity radii of --cav-radii, as multiples of lambda_s/4 at the slotline frequency f0s of sizing.py.
# A cavity of radius lambda_s/4 is "quarter-wave" at f / factor, so 0.6 ... 1.4 scans the band around f0s
CAV_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.4]


# --------------------------------------------------------------------------------------
# Values from code_python/sizing.py (SI units there, converted to mm here). All its inputs (f0s, f0m, fmin, eps_r,
# h, Ws, Z0, Gamma_max, ZT) are set in cell 2 of sizing.py, --zt-values only overrides ZT.
# --------------------------------------------------------------------------------------
def load_sizing():
    # sizing.py sits in code_python/ next to this file (or next to the rewrite/ folder that holds this copy)
    path = next(os.path.join(d, "code_python", "sizing.py") for d in (HERE, os.path.dirname(HERE))
                if os.path.isfile(os.path.join(d, "code_python", "sizing.py")))
    with contextlib.redirect_stdout(io.StringIO()):     # sizing.py prints its summary when it runs
        return runpy.run_path(path)


S = load_sizing()
ER, H = S["eps_r"], S["h"] * 1e3                  # substrate permittivity and thickness (mm)


def feed_dims(zt=None):
    """Dimensions of the feed in mm, from sizing.size(). zt = None: the ZT set in sizing.py."""
    if zt is None:
        r = S["res"]
    else:
        r = S["size"](S["f0s"], S["f0m"], S["fmin"], S["eps_r"], S["h"], S["Ws"], S["Z0"], S["Gamma_max"], ZT=zt)
    return dict(sizing=r,
                w_slot=r["Ws"] * 1e3,                       # slotline width
                d_cav=r["D_cav"] * 1e3,                     # cavity diameter 2 * lambda_s / 4
                r_stub=r["R_stub"] * 1e3,                   # stub length lambda_m / 4, from the strip/slot crossing
                w_50=r["W50"] * 1e3,                        # 50-ohm feed line at the port
                w_sect=[w * 1e3 for w in r["Wn"]],          # W1 (next to 50 ohm) ... Wn (crosses the slot)
                l_sect=[l * 1e3 for l in r["Ln"]],
                w_cross=r["Wm"] * 1e3)                      # strip crossing the slot (Wn, or 50 ohm if N = 0)


DIMS = feed_dims()


def slot_impedance(w_slot_mm, f0s=None):
    # Slotline impedance (Janaswamy & Schaubert, slot_line_design.py) of a slot of width w_slot_mm on the
    # sizing.py substrate, at the slotline frequency f0s of sizing.py (or at f0s in Hz for the initial design)
    with contextlib.redirect_stdout(io.StringIO()):
        return S["slot_line_design"].slotline_z0s(w_slot_mm * 1e-3, S["h"], S["eps_r"], S["f0s"] if f0s is None else f0s)


# --------------------------------------------------------------------------------------
# Geometry helpers (shared by all designs)
# --------------------------------------------------------------------------------------
def stub_outline(x_apex, w_strip, radius, angle, tilt, n=N_STUB, y_end=MS_OVERSHOOT):
    """Radial stub with its parameters as arguments: radial stub fanning towards +y,
    rotated by `tilt` towards +x. Its centre (apex) sits (w/2)/tan(angle/2) before the strip end y_end, so the stub
    overlaps the strip over its full width. `radius` is measured from the apex."""
    half = math.radians(angle / 2.0)
    t = math.radians(tilt)
    apex = [x_apex, y_end - (w_strip / 2.0) / math.tan(half)]
    pts = [apex]
    for i in range(n + 1):
        a = t - half + 2.0 * half * i / n           # angle measured from the +y axis
        pts.append([apex[0] + radius * math.sin(a), apex[1] + radius * math.cos(a)])
    return pts


def stub_dx(w_strip, angle, tilt):
    """Shift of the stub apex from the strip centre line that puts the outer stub edge on the corner of the strip end
    (STUB_DX of vivaldi_final_design.py). The apex never leaves the strip."""
    half = math.radians(angle / 2.0)
    ratio = math.tan(half - math.radians(abs(tilt))) / math.tan(half)
    shift = min((w_strip / 2.0) * (1.0 - ratio), w_strip / 2.0)
    return -math.copysign(shift, tilt)


def radius_from_crossing(w_strip, length, angle, tilt, y_end=MS_OVERSHOOT):
    """Arc radius (from the apex of stub_outline) that puts the arc point on the stub axis `length` away from the
    middle of the strip/slot crossing (x_feed, 0).
    SIDE NOTE: the stub length lambda_m/4 is measured from the middle of the strip/slot crossing, as in the papers.
    This is a definition we may have to change later (e.g. from the apex)."""
    y_a = y_end - (w_strip / 2.0) / math.tan(math.radians(angle / 2.0))    # apex, above the slot centre
    t = math.radians(tilt)
    return -y_a * math.cos(t) + math.sqrt(length**2 - (y_a * math.sin(t))**2)


def feed_stub(x_feed, w_strip, length, angle, tilt):
    radius = radius_from_crossing(w_strip, length, angle, tilt)
    return stub_outline(x_feed + stub_dx(w_strip, angle, tilt), w_strip, radius, angle, tilt)


def taper_half_width(x, x_throat, w_slot, flare):
    # Same exponential flare as the antenna scripts, for any throat position / slot width / flare parameters
    # flare = dict(r_taper, l_board, w_aperture)
    x1, y1 = x_throat, w_slot / 2.0
    x2, y2 = flare["l_board"], flare["w_aperture"] / 2.0
    e1, e2 = math.exp(flare["r_taper"] * x1), math.exp(flare["r_taper"] * x2)
    return (y2 - y1) / (e2 - e1) * math.exp(flare["r_taper"] * x) + (y1 * e2 - y2 * e1) / (e2 - e1)


def flare_outline(x_throat, w_slot, flare):
    xs = [x_throat + (flare["l_board"] - x_throat) * i / (N_TAPER - 1) for i in range(N_TAPER)]
    return [[x, taper_half_width(x, x_throat, w_slot, flare)] for x in xs] + \
           [[x, -taper_half_width(x, x_throat, w_slot, flare)] for x in reversed(xs)]


def stub_gaps(stub, y_strip_end, x_cav_c, d_cav, slot_half):
    """Smallest gaps between the stub (beyond the strip end) and the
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


def distance_to_outline(point, poly):
    """Smallest distance between a point and the edges of a closed polygon."""
    cx, cy = point
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / l2)) if l2 else 0.0
        best = min(best, math.hypot(x1 + t * dx - cx, y1 + t * dy - cy))
    return best


# --------------------------------------------------------------------------------------
# The three microstrip lines. Each returns the strip polygon and what depends on its shape:
#   port_xy, port_dir   middle of the 50-ohm port on the board edge, direction of the port width
#   line_len            centre-line length from the port to the strip/slot crossing
#   lead_50             length of plain 50-ohm line between the port and the transformer
#   depth               how far below the slot axis the line needs board
# --------------------------------------------------------------------------------------
def _side_port(x_feed):
    return dict(port_xy=[x_feed, -W_BOARD / 2], port_dir=[1, 0], line_len=W_BOARD / 2)


def taper_strip(x_feed, c=INITIAL):
    """Microstrip of vivaldi_initial_design.py: 50-ohm line from the side edge, linear width taper, narrow line
    across the slot up to the strip end."""
    y_t1 = -c["l_ms_narrow"]             # taper ends, narrow section starts
    y_t0 = y_t1 - c["l_ms_taper"]        # taper starts
    a, b = c["w_ms"] / 2.0, c["w_ms_x"] / 2.0
    right = [[x_feed + a, -W_BOARD / 2], [x_feed + a, y_t0], [x_feed + b, y_t1], [x_feed + b, c["ms_overshoot"]]]
    left = [[2 * x_feed - px, py] for px, py in reversed(right)]
    return dict(strip=right + left, lead_50=W_BOARD / 2 + y_t0, depth=-y_t0, **_side_port(x_feed))


def straight_strip(x_feed, dims):
    """Staircase: 50-ohm line from the side edge, then sections 1..n, section n ending at the far slot edge, then an
    overshoot of width Wn up to MS_OVERSHOOT."""
    y_bottom = dims["w_slot"] / 2.0 - sum(dims["l_sect"])       # bottom of section 1
    y = y_bottom
    right = [[x_feed + dims["w_50"] / 2, -W_BOARD / 2], [x_feed + dims["w_50"] / 2, y]]
    for w, l in zip(dims["w_sect"], dims["l_sect"]):
        right += [[x_feed + w / 2, y], [x_feed + w / 2, y + l]]
        y += l
    right[-1][1] = max(MS_OVERSHOOT, y)                       # overshoot past the slot, same width as section n
    left = [[2 * x_feed - px, py] for px, py in reversed(right)]
    return dict(strip=right + left, lead_50=W_BOARD / 2 + y_bottom, depth=-y_bottom, **_side_port(x_feed))


def bent_strip(x_feed, dims):
    """Feed of vivaldi_final_design.py: 50-ohm line from the back edge (x = 0) along +x, sections 1 .. BEND_SECTION,
    a 90 deg mitered bend in the middle of section BEND_SECTION, then the other sections along +y (the last one ends
    at the far slot edge) and the crossing width up to MS_OVERSHOOT. Needs N >= BEND_SECTION."""
    w_sect, l_sect = dims["w_sect"], dims["l_sect"]
    k = BEND_SECTION - 1
    wb, lb = w_sect[k], l_sect[k]
    y_run = dims["w_slot"] / 2 - sum(l_sect[k + 1:]) - lb / 2      # centre line of the horizontal run
    # miter (Douville & James, as code_python/mitered_bend.py): outer corner -> cut, along each outer edge
    cut = 2 * wb * (0.52 + 0.65 * math.exp(-1.35 * wb / H))
    xs = [0.0, x_feed - lb / 2 - sum(l_sect[:k])]                  # horizontal: 50 ohm, sections 1 .. k, half k+1
    for l in l_sect[:k]:
        xs.append(xs[-1] + l)
    xs.append(x_feed)
    ys = [y_run, y_run + lb / 2]                                   # vertical: half k+1, sections k+2 .. N, crossing
    for l in l_sect[k + 1:]:
        ys.append(ys[-1] + l)
    ys.append(max(MS_OVERSHOOT, ys[-1]))
    hor = list(zip(xs, xs[1:], [dims["w_50"]] + w_sect[:k + 1]))
    ver = list(zip(ys, ys[1:], w_sect[k:] + [dims["w_cross"]]))
    bottom = [[x, y_run - w / 2] for x0, x1, w in hor for x in (x0, x1)]
    right = [[x_feed + w / 2, y] for y0, y1, w in ver for y in (y0, y1)]
    top = [[x, y_run + w / 2] for x0, x1, w in hor for x in (x0, x1)]
    left = [[x_feed - w / 2, y] for y0, y1, w in ver for y in (y0, y1)]
    bottom[-1][0], right[0][1] = x_feed + wb / 2 - cut, y_run - wb / 2 + cut   # miter cut across the outer corner
    top[-1][0], left[0][1] = x_feed - wb / 2, y_run + wb / 2                   # inner corner
    poly = bottom + right + left[::-1] + top[::-1]
    poly = [p for i, p in enumerate(poly) if p != poly[i - 1]]     # drop repeated points (equal widths)
    return dict(strip=poly, port_xy=[0.0, y_run], port_dir=[0, 1], line_len=x_feed - y_run,
                lead_50=xs[1], depth=-y_run + wb / 2)


# --------------------------------------------------------------------------------------
# The designs
# --------------------------------------------------------------------------------------
FLARE = dict(r_taper=R_TAPER, l_board=L_BOARD, w_aperture=W_APERTURE)       # flare of the sizing.py designs


def min_offset(angle=STUB_ANGLE, tilt=STUB_TILT, d_cav=None, zt=None):
    """Smallest cavity edge -> microstrip distance that keeps the stub STUB_CLEARANCE away from the cavity. The same
    for the straight and bent feeds, so their slot side is identical."""
    dims = feed_dims(zt)
    d_cav = dims["d_cav"] if d_cav is None else d_cav
    offset = dims["w_cross"] / 2.0 + 0.5
    while True:
        x_feed = X_CAV + d_cav + offset
        gap = stub_gaps(feed_stub(x_feed, dims["w_cross"], dims["r_stub"], angle, tilt), MS_OVERSHOOT,
                        X_CAV + d_cav / 2, d_cav, lambda x: dims["w_slot"] / 2)[0]
        if gap >= STUB_CLEARANCE:
            return offset
        offset = round(offset + 0.1, 3)


def design(family, full, angle=None, offset=None, tilt=STUB_TILT, d_cav=None, zt=None, tag=""):
    """One Chebyshev design: feed line `family` ("straight" or "bent") with its stub, plus the slot side sized by
    sizing.py. zt = None: the ZT set in sizing.py."""
    dims = feed_dims(zt)
    angle = STUB_ANGLE if angle is None else angle
    d_cav = dims["d_cav"] if d_cav is None else d_cav
    if offset is None:
        offset = FEED_OFFSET if FEED_OFFSET is not None else min_offset(angle, tilt, d_cav, zt)
    x_feed = X_CAV + d_cav + offset
    w_cross = dims["w_cross"]
    problems = []                                   # reasons why this line cannot be built at all
    if family == "bent" and len(dims["w_sect"]) >= BEND_SECTION:
        line = bent_strip(x_feed, dims)
    else:
        if family == "bent":
            problems.append(f"only {len(dims['w_sect'])} section(s), the bend is in section {BEND_SECTION}")
        line = straight_strip(x_feed, dims)
    strip = line.pop("strip")
    d = dict(name=f"Feed_{family}", family=family, stub_angle=angle, stub_tilt=tilt, w_slot=dims["w_slot"],
             d_cav=d_cav, x_cav=X_CAV, x_feed=x_feed, x_throat=x_feed + CROSS_TO_THROAT, flare=FLARE,
             metal=[strip, feed_stub(x_feed, w_cross, dims["r_stub"], angle, tilt)], y_strip_end=MS_OVERSHOOT,
             w_cross=w_cross, feed_offset=offset, w_port=dims["w_50"], zt=zt, dims=dims, build_problems=problems,
             eps_r=ER, t_sub=H, tan_d=TAN_D, stub_clearance=STUB_CLEARANCE, z_slot=slot_impedance(dims["w_slot"]),
             **line)
    return _finish(d, full, tag)


def design_initial(full):
    """The "taper" design: everything from INITIAL (vivaldi_initial_design.py), nothing from sizing.py or the
    constants above. It is never swept: the sweeps compare the Chebyshev feeds with each other, this one is the
    reference they are measured against."""
    c = INITIAL
    x_feed = c["x_cav"] + c["d_cav"] + c["feed_offset"]
    line = taper_strip(x_feed)
    strip = line.pop("strip")
    stub = stub_outline(x_feed, c["w_ms_x"], c["r_stub"], c["a_stub"], c["stub_tilt"], n=c["n_stub"],
                        y_end=c["ms_overshoot"])
    d = dict(name="Feed_taper", family="taper", stub_angle=c["a_stub"], stub_tilt=c["stub_tilt"],
             w_slot=c["w_slot"], d_cav=c["d_cav"], x_cav=c["x_cav"], x_feed=x_feed,
             x_throat=c["x_cav"] + c["d_cav"] + c["l_slot"],
             flare=dict(r_taper=c["r_taper"], l_board=c["l_board"], w_aperture=c["w_aperture"]),
             metal=[strip, stub], y_strip_end=c["ms_overshoot"], w_cross=c["w_ms_x"], feed_offset=c["feed_offset"],
             w_port=c["w_ms"], zt=None, dims=None, build_problems=[], eps_r=c["eps_r"], t_sub=c["t_sub"],
             tan_d=c["tan_d"], stub_clearance=c["stub_clearance"], z_slot=slot_impedance(c["w_slot"], F0S_INITIAL * 1e9),
             **line)
    return _finish(d, full)


def _finish(d, full, tag=""):
    d["x_cav_c"] = d["x_cav"] + d["d_cav"] / 2.0
    d["full"] = full
    d["x_end"] = d["flare"]["l_board"] if full else d["x_feed"] + L_OUT
    if full:
        d["slot_half"] = lambda x: (taper_half_width(x, d["x_throat"], d["w_slot"], d["flare"]) if x > d["x_throat"]
                                    else d["w_slot"] / 2.0)
    else:
        d["slot_half"] = lambda x: d["w_slot"] / 2.0
    if not full:
        d["name"] += "_cut"
    d["name"] += tag                                 # sweep: one design name per value, e.g. ..._A67p5, ..._R11p9
    return d


# What each sweep changes: design keyword, name tag, legend label, plot title
SWEEPS = {
    "angle":  dict(kw=lambda v: {"angle": v}, tag="A", label="{:g} deg", title="radial stub angle",
                   project=PROJECT_SWEEP, file="feed_stub_sweep"),
    "radius": dict(kw=lambda v: {"d_cav": 2.0 * v}, tag="R", label="R = {:g} mm", title="cavity radius",
                   project=PROJECT_CAV_SWEEP, file="feed_cavity_sweep"),
    "zt":     dict(kw=lambda v: {"zt": v}, tag="Z", label="ZT = {:g} ohm", title="target ZT",
                   project=PROJECT_ZT_SWEEP, file="feed_zt_sweep"),
}


def sweep_designs(param, values, full, families=FAMILIES, tilt=STUB_TILT):
    """One design per (Chebyshev feed, value of `param`), everything else fixed (same stub tilt for every design),
    plus the initial-design reference once. Values whose geometry collides with something are skipped."""
    s = SWEEPS[param]

    def tag(v):
        return f"_{s['tag']}{v:g}".replace(".", "p")

    swept = [f for f in families if f != "taper"]
    kept = [design_initial(full)] if "taper" in families else []
    offset = FEED_OFFSET
    if offset is None:      # same microstrip -> cavity distance for every value, set by the worst kept value
        ok = [v for v in values
              if any(not design_problems(design(f, full, tilt=tilt, **s["kw"](v))) for f in swept)] or values
        offset = max(min_offset(tilt=tilt, **s["kw"](v)) for v in ok)
    for family in swept:
        for v in values:
            d = design(family, full, offset=offset, tilt=tilt, tag=tag(v), **s["kw"](v))
            d["sweep_param"], d["sweep_value"], d["sweep_label"] = param, v, s["label"].format(v)
            problems = design_problems(d)
            if problems:
                print(f"[skipped] {d['name']}: " + "; ".join(problems))
            else:
                kept.append(d)
    assert any(d["family"] != "taper" for d in kept), f"No {s['title']} of the sweep gives a valid geometry."
    return kept


def design_problems(d):
    if d["build_problems"]:
        return d["build_problems"]
    problems = []
    gap_cav, gap_slot = stub_gaps(d["metal"][1], d["y_strip_end"], d["x_cav_c"], d["d_cav"], d["slot_half"])
    if gap_cav < d["stub_clearance"] - 1e-9:
        problems.append(f"stub is {gap_cav:.2f} mm from the cavity")
    if gap_slot < 0.5 - 1e-6:                       # same limit as the antenna scripts
        problems.append(f"stub is {gap_slot:.2f} mm from the slot / flare")
    if d["depth"] >= W_BOARD / 2.0:
        problems.append(f"the line needs {d['depth']:.1f} mm below the slot, more than half the board")
    if d["lead_50"] <= 0:
        problems.append("the transformer does not fit between the port and the slot")
    xs = [p[0] for poly in d["metal"] for p in poly]
    if max(xs) >= d["x_end"] - 1.0:
        problems.append("stub runs past the end of the board (raise L_OUT)")
    if distance_to_outline((d["x_cav_c"], 0.0), d["metal"][0]) <= d["d_cav"] / 2.0:
        problems.append("microstrip runs over the cavity")
    if d["full"] and d["x_throat"] >= d["flare"]["l_board"] - 20.0:
        problems.append("almost no flare left on the board")
    return problems


def check_parameters(designs):
    for d in designs:
        problems = design_problems(d)
        assert not problems, f"{d['name']}: " + "; ".join(problems) + "."
        if d["lead_50"] < 2.0:
            print(f"[warning] {d['name']}: only {d['lead_50']:.2f} mm of 50-ohm line between the port and the "
                  "transformer")


def describe(designs):
    r = S["res"]
    print(f"sizing.py: er = {ER}, h = {H:g} mm, f0s = {S['f0s'] * 1e-9:.3f} GHz, f0m = {S['f0m'] * 1e-9:.3f} GHz, "
          f"slot {DIMS['w_slot']:g} mm: Zos = {r['Z0s']:.1f} ohm, n = {r['n']:.3f}, n^2 Zos = {r['Z_n2']:.1f} ohm")
    seen = set()
    for d in designs:                                # one block per transformer (per ZT)
        if d["zt"] in seen:
            continue
        seen.add(d["zt"])
        if d["dims"] is None:
            continue
        m = d["dims"]
        s = m["sizing"]
        print(f"  ZT = {s['ZT']:.1f} ohm: N = {s['N']}, crossing strip Z0m = {s['Z0m']:.1f} ohm "
              f"(W = {m['w_cross']:.3f} mm), junction |Gamma| (ideal stubs) = {abs(s['gamma_junction']):.3f}")
        print(f"    cavity diameter 2*lambda_s/4 = {m['d_cav']:.2f} mm, stub lambda_m/4 = {m['r_stub']:.2f} mm "
              f"(from the strip/slot crossing), 50-ohm width = {m['w_50']:.3f} mm")
        for i, (z, w, l) in enumerate(zip(s["Zn"], m["w_sect"], m["l_sect"]), 1):
            print(f"    section {i}: Z = {z:6.2f} ohm   W = {w:.3f} mm   L = {l:.3f} mm")
    if any(d["family"] == "taper" for d in designs):
        c = INITIAL
        print(f"  initial design (vivaldi_initial_design.py, frozen): f0s = {F0S_INITIAL:.3f} GHz, slot {c['w_slot']:g} mm "
              f"(Zos = {slot_impedance(c['w_slot'], F0S_INITIAL * 1e9):.1f} ohm), cavity diameter {c['d_cav']:g} mm, "
              f"50-ohm W = {c['w_ms']:g} mm, taper {c['l_ms_taper']:g} mm to W = {c['w_ms_x']:g} mm, narrow "
              f"{c['l_ms_narrow']:g} mm, stub R = {c['r_stub']:g} mm from its apex, feed offset {c['feed_offset']:g} mm")
    for d in designs:
        print(f"{d['name']}: slot {d['w_slot']:g} mm (Zos = {d['z_slot']:.1f} ohm), cavity R = {d['d_cav'] / 2:.2f} mm, "
              f"x_feed = {d['x_feed']:.2f} mm (offset {d['feed_offset']:.2f} mm), stub angle {d['stub_angle']:g} deg, "
              f"tilt {d['stub_tilt']:g} deg, board x = 0..{d['x_end']:.1f} mm, substrate er = {d['eps_r']:g}, "
              f"h = {d['t_sub']:g} mm")
        if not d["full"]:
            print(f"    slot port at the board end, x = {d['x_end'] - d['w_slot']:.2f}..{d['x_end']:.2f} mm")
        print(f"    port -> crossing {d['line_len']:.1f} mm, 50-ohm lead {d['lead_50']:.1f} mm, "
              f"needs {d['depth']:.1f} mm of board below the slot axis")


# --------------------------------------------------------------------------------------
# Matplotlib preview
# --------------------------------------------------------------------------------------
def preview(designs, path="feed_compare_preview.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    # Stub-angle sweep: one panel per feed with the stubs of all angles drawn as outlines on it.
    # Cavity / ZT sweep: one panel per (feed, value), since the whole feed changes with the value.
    families = {}
    for d in designs:
        families.setdefault(d["family"], []).append(d)
    param = designs[0].get("sweep_param")
    per_design = param in ("radius", "zt")
    if per_design:
        ncol = max(len(g) for g in families.values())
        fig, axes = plt.subplots(len(families), ncol, figsize=(4.5 * ncol, 6.5 * len(families)), squeeze=False)
        axes_list, panels = [], []
        for r, group in enumerate(families.values()):
            for k in range(ncol):
                if k < len(group):
                    axes_list.append(axes[r][k])
                    panels.append([group[k]])
                else:
                    axes[r][k].axis("off")
    else:
        panels = list(families.values())
        fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7), squeeze=False)
        axes_list = list(axes[0])
    for ax, group in zip(axes_list, panels):
        d = group[0]
        sweep = len(group) > 1
        ax.add_patch(Rectangle((0, -W_BOARD / 2), d["x_end"], W_BOARD, fc="#c9a25a", ec="k",
                               label="ground metal (top)"))
        slot = dict(fc="white", ec="k", lw=0.6)
        ax.add_patch(Circle((d["x_cav_c"], 0), d["d_cav"] / 2, **slot))
        x_slot_end = d["x_throat"] if d["full"] else d["x_end"]
        ax.add_patch(Rectangle((d["x_cav_c"], -d["w_slot"] / 2), x_slot_end - d["x_cav_c"], d["w_slot"],
                               fc="white", ec="none"))
        if d["full"]:
            ax.add_patch(Polygon(flare_outline(d["x_throat"], d["w_slot"], d["flare"]), **slot))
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
        ax.plot(*d["port_xy"], "rv" if d["port_dir"][0] else "r>", ms=10, label="50-ohm port")
        x_max = max(g["x_end"] for g in designs)                        # same scale everywhere
        ax.set_xlim(-5, x_max + 5)
        ax.set_ylim(-W_BOARD / 2 - 5, W_BOARD / 2 + 5)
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

    # ---- substrate: one FR4 material per (eps_r, tan d) in the project, thickness per design -------------
    t_sub = d["t_sub"]
    mat_name = f"FR4_er{d['eps_r']:g}_tand{d['tan_d']:g}".replace(".", "p")
    if not hfss.materials.exists_material(mat_name):
        mat = hfss.materials.add_material(mat_name)
        mat.permittivity = d["eps_r"]
        mat.dielectric_loss_tangent = d["tan_d"]
    x_end = d["x_end"]
    m.create_box([0, -W_BOARD / 2, 0], [x_end, W_BOARD, t_sub], name="Substrate", material=mat_name)

    # ---- top metal: ground minus (cavity + slotline [+ flare]) -----------------------
    ground = m.create_rectangle("XY", [0, -W_BOARD / 2, t_sub], [x_end, W_BOARD], name="Ground")
    cavity = m.create_circle("XY", [d["x_cav_c"], 0, t_sub], d["d_cav"] / 2, name="Cavity")
    x_slot_end = d["x_throat"] if d["full"] else x_end
    slotline = m.create_rectangle("XY", [d["x_cav_c"], -d["w_slot"] / 2, t_sub],
                                  [x_slot_end - d["x_cav_c"], d["w_slot"]], name="Slotline")
    openings = [cavity, slotline]
    if d["full"]:
        openings.append(polygon(flare_outline(d["x_throat"], d["w_slot"], d["flare"]), t_sub, "Flare"))
    m.unite(openings)
    m.subtract(ground, cavity, keep_originals=False)

    # ---- bottom metal: microstrip + stub -----------------------------------------------
    parts = [polygon(poly, 0, f"Feed{i}") for i, poly in enumerate(d["metal"])]
    m.unite(parts)
    strip = parts[0]
    ground.color, strip.color = (200, 160, 60), (30, 110, 180)
    if USE_COPPER:
        hfss.assign_finite_conductivity([ground.name, strip.name], material="copper", name="Metal")
    else:
        hfss.assign_perfecte_to_sheets([ground.name, strip.name], name="Metal")

    # ---- port 1: 50-ohm lumped port at the board edge (strip z = 0 -> ground z = h) ----
    (px, py), (ux, uy), half = d["port_xy"], d["port_dir"], d["w_port"] / 2
    x0, y0, x1, y1 = px - ux * half, py - uy * half, px + ux * half, py + uy * half
    p1 = m.create_polyline([[x0, y0, 0], [x1, y1, 0], [x1, y1, t_sub], [x0, y0, t_sub]],
                           cover_surface=True, close_surface=True, name="PortSheet1")
    hfss.lumped_port(assignment=p1.name, create_port_sheet=False,
                     integration_line=[[px, py, 0], [px, py, t_sub]],
                     impedance=50, name="P1", renormalize=True)

    # ---- port 2 (cut model only): across the slot gap at the board end, Zos ----------
    if not d["full"]:
        w = d["w_slot"]
        p2 = m.create_rectangle("XY", [x_end - w, -w / 2, t_sub], [w, w], name="PortSheet2")
        hfss.lumped_port(assignment=p2.name, create_port_sheet=False,
                         integration_line=[[x_end - w / 2, -w / 2, t_sub], [x_end - w / 2, w / 2, t_sub]],
                         impedance=round(d["z_slot"], 2), name="P2", renormalize=True)

    # ---- radiation boundary and analysis ------------------------------------------------
    hfss.create_open_region(frequency=f"{F_LO}GHz", boundary="Radiation")
    setup = hfss.create_setup("Setup1", Frequency=f"{F_HI}GHz", MaximumPasses=MAX_PASSES,
                              MaxDeltaS=MAX_DELTA_S, MinimumConvergedPasses=2)
    try:
        ok = setup.enable_adaptive_setup_broadband(f"{F_LO}GHz", f"{F_HI}GHz", MAX_PASSES, MAX_DELTA_S)
    except Exception as err:                                   # noqa: BLE001
        ok = False
        print(f"[warning] broadband adaptive not set: {err}")
    if not ok:
        print(f"[warning] falling back to single-frequency adaptive meshing at {F_HI} GHz")
    hfss.create_linear_count_sweep(setup.name, "GHz", F_LO - 1.0, F_HI + 1.0,
                                   num_of_freq_points=SWEEP_POINTS, name="Sweep", sweep_type="Interpolating",
                                   save_fields=False)
    m.fit_all()
    return setup.name


def build_all(designs, non_graphical=False, version=None, project=PROJECT):
    """Build every design in the same AEDT project (one HFSS design per entry of `designs`)."""
    from ansys.aedt.core import Hfss

    hfss = None
    for d in designs:
        if hfss is None:
            hfss = Hfss(project=project, design=d["name"], solution_type="Modal", version=version,
                        non_graphical=non_graphical, new_desktop=True)
        else:
            hfss.insert_design(d["name"])          # same project, the app now points to the new design
        build_design(hfss, d)
        hfss.save_project()
    print(f"Project saved to {hfss.project_file}")
    return hfss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="draw the outlines only, without HFSS")
    ap.add_argument("--full", action="store_true", help="include the flare (whole antenna) instead of the cut model")
    ap.add_argument("--only", choices=FAMILIES, nargs="+", help="build only some of the three feeds")
    ap.add_argument("--stub-angles", type=float, nargs="+", metavar="DEG",
                    help="sweep the radial stub opening angle (degrees), e.g. --stub-angles 60 75 90 105 120")
    ap.add_argument("--cav-radii", type=float, nargs="*", metavar="MM",
                    help="sweep the cavity radius (mm); without values: CAV_FACTORS x lambda_s/4")
    ap.add_argument("--zt-values", type=float, nargs="+", metavar="OHM",
                    help="sweep the target impedance ZT (ohm), e.g. --zt-values 60 70 80 87.3")
    ap.add_argument("--stub-tilt", type=float, default=STUB_TILT, metavar="DEG",
                    help=f"stub axis from +y towards +x, used by all feeds (default {STUB_TILT:g})")
    ap.add_argument("--non-graphical", action="store_true", help="run HFSS without the GUI")
    ap.add_argument("--version", default=None, help='AEDT version, e.g. "2025.1" (default: newest installed)')
    args = ap.parse_args()

    families = [f for f in FAMILIES if not args.only or f in args.only]
    sweeps = [p for p, on in (("angle", bool(args.stub_angles)), ("radius", args.cav_radii is not None),
                              ("zt", bool(args.zt_values))) if on]
    assert len(sweeps) <= 1, "Sweep only one of: the stub angle, the cavity radius, ZT."
    param = sweeps[0] if sweeps else None
    if param is None:
        designs = [design_initial(args.full) if f == "taper" else design(f, args.full, tilt=args.stub_tilt)
                   for f in families]
    else:
        if param == "angle":
            values = args.stub_angles
            assert all(0 < a < 180 for a in values), "Stub angles must lie between 0 and 180 degrees."
        elif param == "radius":
            values = args.cav_radii or [round(f * DIMS["d_cav"] / 2.0, 1) for f in CAV_FACTORS]
            assert all(r > 0 for r in values), "Cavity radii must be positive."
        else:
            values = args.zt_values
            assert all(z > 0 for z in values), "ZT values must be positive."
        designs = sweep_designs(param, sorted(set(values)), args.full, families, tilt=args.stub_tilt)
    check_parameters(designs)
    describe(designs)
    if args.preview:
        preview(designs, f"{SWEEPS[param]['file']}_preview.png" if param else "feed_compare_preview.png")
    else:
        app = build_all(designs, non_graphical=args.non_graphical, version=args.version,
                        project=SWEEPS[param]["project"] if param else PROJECT)
        if args.non_graphical:
            app.release_desktop()
