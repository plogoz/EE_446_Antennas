# File name: vivaldi_extended.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg
"""
Variant of vivaldi_simple.py: the microstrip-fed Vivaldi with edge slots, a substrate extension past the mouth and
printed copper directors on it (Yagi-style, for low-band directivity). Three one-at-a-time sweeps aimed at 2-3 GHz
directivity: dir_len (director length), W_aperture (wider mouth; the board widens with it so the fin metal at the mouth
stays FIN_MOUTH wide) and L_board (longer metal flare). Everything else is fixed; L_ext follows the director layout.
Builds the antenna in HFSS (all dimensions in mm).
No checks, no preview, no post-processing: open the design in HFSS to inspect it.
Feed sizing (substrate, slot width, cavity, Chebyshev transformer, stub length) comes from code_python/sizing.py.
Flare: exponential through the throat (W_SLOT/2) and the aperture (W_APERTURE/2), opening rate R_TAPER (1/mm),
drawn by HFSS as exact equation-based curves. Each Optimetrics sweep writes S11, gain and directivity reports + CSV
per variation. Baselines: USE_DIR = False (extension only) and USE_EXT = False (no extension),
each with SWEEP = None.
Be on EPFL's VPN, and use Python 3.12.
"""
import contextlib
import io
import math
import os
import runpy

with contextlib.redirect_stdout(io.StringIO()):     # sizing.py prints its summary
    R = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_python", "sizing.py"))["res"]

SOLVE = True                # True: solve after building; False: build only
SWEEP = None           # "dir_len", "W_aperture", "L_board", "all" (one at a time), or None = nominal design only

# ---- design parameters (mm, GHz) ---------------------------------------------------------
F_LO, F_HI = 2.0, 7.0
EPS_R, TAN_D, T_SUB = R["eps_r"], 0.02, R["h"] * 1e3            # FR4 substrate
L_BOARD = 200.0                                                # board (metal flare) length, swept as L_board
FIN_MOUTH = 20.0                                               # fin metal width at the mouth: W_board = W_aperture + 2*FIN_MOUTH
L_BOARD_RANGE = (200.0, 300.0, 25.0)                           # L_board sweep: 1.33 -> 2.0 lambda at 2 GHz
W_APERTURE_RANGE = (80.0, 140.0, 20.0)                         # W_aperture sweep: 0.53 -> 0.93 lambda at 2 GHz
D_CAV, X_CAV = R["D_cav"] * 1e3, 10.0                         # cavity diameter, board back edge -> cavity
CROSS_TO_THROAT = 2.0                                          # strip crossing -> flare throat
W_SLOT, W_APERTURE, R_TAPER = R["Ws"] * 1e3, 80.0, 0.015        # 0.03 de base
W_BOARD = W_APERTURE + 2 * FIN_MOUTH                           # 120 mm at the nominal 80 mm aperture
W_MS, W_MS_X = R["W50"] * 1e3, R["Wm"] * 1e3                   # 50-ohm width, width where the strip crosses the slot
W_SECT = [w * 1e3 for w in R["Wn"]]                            # Chebyshev section widths (50 ohm side first)
L_SECT = [l * 1e3 for l in R["Ln"]]                            # Chebyshev section lengths
FEED_OFFSET = None          # cavity edge -> strip centre line; None = closest position allowed by STUB_CLEARANCE
BEND_SECTION = 3            # Chebyshev section (1 = 50-ohm side) whose middle holds the 90-degree mitered bend
MS_OVERSHOOT = 1.0          # strip end past the slot centre
STUB_LEN, A_STUB, STUB_TILT, STUB_CLEARANCE, N_STUB = R["R_stub"] * 1e3, 90.0, 25.0, 1.0, 16
USE_COPPER, MAX_PASSES, MAX_DELTA_S = True, 15, 0.02
SWEEP_POINTS, FIELD_STEP, FF_STEP = 701, 0.5, 2   # 0.5 GHz field steps so 2, 2.5 and 3 GHz are all solved

# ---- edge slots (after Liu, Zhu, Zhou, "Improved design of Vivaldi antenna with loading resistance") -----------
# Three rectangular slots cut in from the outer edge of each fin, mirrored top/bottom, to raise low-frequency gain.
# Placement follows the paper's layout relative to the flare, not the board edge: each slot centre sits at a fraction
# of the flare length measured from the throat (paper: slot group spans about 25-68 % of the flare).
# Depths are electrical, not copied: each slot is about a quarter of the effective wavelength at a choke frequency
# spread across the band (eps_eff ~ (eps_r + 1)/2 for a slot on the board edge), longest nearest the throat as in
# the paper. These are a starting point: sweep "slot_shift" (moves the group along the flare) and "slot_scale"
# (multiplies all depths). Fixed here at their chosen values (slot_shift = 0, slot_scale = 1).
USE_SLOTS = True
SLOT_F = {"ls1": 2.0, "ls2": 3.5, "ls3": 6.0}                          # choke frequency of each slot (GHz)
SLOT_FRAC = {"ls1": 0.25, "ls2": 0.45, "ls3": 0.68}                    # slot centre, fraction of flare from throat
SLOT_EPS_EFF = (EPS_R + 1) / 2
SLOT_LS = {n: round(300 / (f * math.sqrt(SLOT_EPS_EFF)) / 4, 2) for n, f in SLOT_F.items()}   # depth (mm), lambda_eff/4
SLOT_W = 4.0                                                           # slot width (mm)
SLOT_CLEARANCE = 2.0                                                   # min metal between a slot tip and the flare edge

# ---- substrate extension past the mouth (bare FR4, no copper) ---------------------------------------------------
# Acts as a weak surface-wave director / lens (Milligan 10-5): lengthens the endfire structure, mostly helps the high
# band (thin FR4 barely guides at 2 GHz). "taper" narrows it from the board width to EXT_TIP to cut the end
# reflection, as Milligan's terminal taper on dielectric rods; "rect" keeps the full board width.
# Baseline for comparison: USE_EXT = False (a zero-length extension is not a valid HFSS solid, so the sweep starts > 0).
USE_EXT = True
EXT_SHAPE = "rect"                                                     # "rect" (needed under full-length directors) or "taper"
L_EXT = 30.0                                                           # extension length (mm), used only when USE_DIR = False
EXT_TIP = 10.0                                                         # tip width for "taper" (mm)

# ---- printed directors on the extension (Yagi-style, Milligan 10-3) ------------------------------------------------
# Copper strips on the top layer, across the board (parallel to y, like the Vivaldi's E-field across the slot), centred
# on the axis. They couple to the field at 2-3 GHz, where the thin FR4 extension alone does not guide.
# Starting values are estimates: a director slightly shorter than resonant (~0.4 lambda at 2-3 GHz on thin FR4), spaced
# 0.15-0.3 lambda. Gain comes from length along the axis, not from the number of strips. A 55-60 mm strip is ~1.4 lambda
# at 7 GHz: check the high band does not get worse.
# L_ext = first-director distance + (N_DIR - 1) * spacing + half a strip width + end margin, so it follows the layout.
USE_DIR = True
N_DIR = 2                                                              # number of director strips
DIR_LEN = 58.0                                                         # strip length across the board (mm)
DIR_W = 3.0                                                            # strip width along the axis (mm)
DIR_GAP0 = 20.0                                                        # mouth -> first strip centre (mm)
DIR_SP = 25.0                                                          # strip centre-to-centre spacing (mm)
DIR_MARGIN = 15.0                                                      # last strip edge -> end of the extension (mm)
DIR_LEN_RANGE = (45.0, 70.0, 5.0)                                      # dir_len sweep (start, stop, step)
if USE_DIR:
    L_EXT = DIR_GAP0 + (N_DIR - 1) * DIR_SP + DIR_W / 2 + DIR_MARGIN

# ---- derived geometry --------------------------------------------------------------------
X_CAV_C = X_CAV + D_CAV / 2
HALF, TILT = math.radians(A_STUB / 2), math.radians(STUB_TILT)
Y_APEX = MS_OVERSHOOT - (W_MS_X / 2) / math.tan(HALF)          # stub apex, just inside the strip end
R_STUB = -Y_APEX * math.cos(TILT) + math.sqrt(STUB_LEN**2 - (Y_APEX * math.sin(TILT))**2)  # STUB_LEN from the crossing


def stub(x):
    """Radial stub polygon, apex at (x, Y_APEX), fanning towards +y and tilted towards +x."""
    angles = [TILT - HALF + 2 * HALF * i / N_STUB for i in range(N_STUB + 1)]
    return [[x, Y_APEX]] + [[x + R_STUB * math.sin(a), Y_APEX + R_STUB * math.cos(a)] for a in angles]


def cavity_gap(x):
    """Smallest distance between the cavity and the part of the stub that sticks out of the strip."""
    (ax, ay), arc = stub(x)[0], stub(x)[1:]
    pts = [(ax + (px - ax) * k / 40, ay + (py - ay) * k / 40) for px, py in arc for k in range(1, 41)]
    return min((math.hypot(px - X_CAV_C, py) - D_CAV / 2 for px, py in pts if py > MS_OVERSHOOT), default=math.inf)


if FEED_OFFSET is None:
    FEED_OFFSET = W_MS_X / 2 + 0.5
    while cavity_gap(X_CAV + D_CAV + FEED_OFFSET) < STUB_CLEARANCE:
        FEED_OFFSET = round(FEED_OFFSET + 0.1, 3)
X_FEED = X_CAV + D_CAV + FEED_OFFSET                           # strip centre line
L_SLOT = FEED_OFFSET + CROSS_TO_THROAT                         # uniform slotline: cavity edge -> flare throat
X_THROAT = X_CAV + D_CAV + L_SLOT


def flare_y(x, l_board=L_BOARD, w_ap=W_APERTURE):
    """Flare half-width (mm) at board position x: same exponential as FLARE_Y below."""
    l_flare = l_board - X_THROAT
    return W_SLOT / 2 + (w_ap / 2 - W_SLOT / 2) * (math.exp(R_TAPER * (x - X_THROAT)) - 1) / (math.exp(R_TAPER * l_flare) - 1)


def frange(start, stop, step):
    n = round((stop - start) / step)
    return [start + i * step for i in range(n + 1)]


if USE_SLOTS:       # every slot must stay on the flare and clear of its edge, for every swept board length and aperture
    for lb_ in frange(*L_BOARD_RANGE) + [L_BOARD]:
        for wa in frange(*W_APERTURE_RANGE) + [W_APERTURE]:
            l_flare = lb_ - X_THROAT
            for name, frac in SLOT_FRAC.items():
                xc = X_THROAT + frac * l_flare
                x0, x1 = xc - SLOT_W / 2, xc + SLOT_W / 2
                if x0 <= X_THROAT or x1 >= lb_ or (wa / 2 + FIN_MOUTH) - SLOT_LS[name] - flare_y(x1, lb_, wa) < SLOT_CLEARANCE:
                    raise ValueError(f"slot {name} leaves the flare or comes within {SLOT_CLEARANCE} mm of its edge "
                                     f"(L_board = {lb_}, W_aperture = {wa})")


if USE_EXT:
    if EXT_SHAPE not in ("taper", "rect"):
        raise ValueError('EXT_SHAPE must be "taper" or "rect"')
    if EXT_SHAPE == "taper" and not (0 < EXT_TIP <= W_BOARD):
        raise ValueError("EXT_TIP must be positive and no wider than the board")
    if L_EXT <= 0:
        raise ValueError("L_ext must be > 0: use USE_EXT = False for the no-extension baseline")
if USE_DIR:
    if not USE_EXT:
        raise ValueError("directors need the substrate extension: set USE_EXT = True")
    if N_DIR < 1 or DIR_SP <= DIR_W or DIR_GAP0 <= DIR_W / 2:
        raise ValueError("directors overlap each other or the mouth: check N_DIR, DIR_SP, DIR_GAP0 and DIR_W")
    for i in range(N_DIR):      # substrate under every strip must be wider than the longest swept strip
        x_edge = DIR_GAP0 + i * DIR_SP + DIR_W / 2
        width = W_BOARD if EXT_SHAPE == "rect" else W_BOARD - (W_BOARD - EXT_TIP) * x_edge / L_EXT
        if max(DIR_LEN, DIR_LEN_RANGE[1]) > width - 2:
            raise ValueError(f"director {i + 1} overhangs the substrate ({width:.1f} mm wide there): "
                             "use EXT_SHAPE = 'rect', a wider EXT_TIP or shorter directors")

# One-at-a-time sweeps (start, stop, step); everything else stays at its value above
SWEEPS = {"W_aperture": tuple(f"{v}mm" for v in W_APERTURE_RANGE), "L_board": tuple(f"{v}mm" for v in L_BOARD_RANGE)}
if USE_DIR:
    SWEEPS = {"dir_len": tuple(f"{v}mm" for v in DIR_LEN_RANGE), **SWEEPS}
if SWEEP not in (None, "all", *SWEEPS):
    raise ValueError(f'SWEEP must be None, "all" or one of {list(SWEEPS)} (dir_len needs USE_DIR = True)')

# Microstrip: 50-ohm line from the port at x = 0 (y-z plane) along +x, sections 1 .. BEND_SECTION, a 90-degree
# mitered bend in the middle of BEND_SECTION, then the other sections along +y (the last one ends at the far slot
# edge) and W_MS_X up to MS_OVERSHOOT past the slot centre.
# Miter (Douville & James, as code_python/mitered_bend.py): the cut starts X*sqrt(2) = A + W from the outer corner.
k = BEND_SECTION - 1
wb, lb = W_SECT[k], L_SECT[k]
Y_RUN = W_SLOT / 2 - sum(L_SECT[k + 1:]) - lb / 2              # centre line of the horizontal run
CUT = 2 * wb * (0.52 + 0.65 * math.exp(-1.35 * wb / T_SUB))    # outer corner -> miter cut, along each outer edge
xs = [0.0, X_FEED - lb / 2 - sum(L_SECT[:k])]                  # horizontal pieces: 50 ohm, sections 1 .. k, half k+1
for l in L_SECT[:k]:
    xs.append(xs[-1] + l)
xs.append(X_FEED)
ys = [Y_RUN, Y_RUN + lb / 2]                                   # vertical pieces: half k+1, sections k+2 .. N, W_MS_X
for l in L_SECT[k + 1:]:
    ys.append(ys[-1] + l)
ys.append(max(MS_OVERSHOOT, ys[-1]))
h = list(zip(xs, xs[1:], [W_MS] + W_SECT[:k + 1]))
v = list(zip(ys, ys[1:], W_SECT[k:] + [W_MS_X]))
bottom = [[x, Y_RUN - w / 2] for x0, x1, w in h for x in (x0, x1)]
right = [[X_FEED + w / 2, y] for y0, y1, w in v for y in (y0, y1)]
top = [[x, Y_RUN + w / 2] for x0, x1, w in h for x in (x0, x1)]
left = [[X_FEED - w / 2, y] for y0, y1, w in v for y in (y0, y1)]
bottom[-1][0], right[0][1] = X_FEED + wb / 2 - CUT, Y_RUN - wb / 2 + CUT   # miter cut across the outer corner
top[-1][0], left[0][1] = X_FEED - wb / 2, Y_RUN + wb / 2                 # inner corner
FEED = bottom + right + left[::-1] + top[::-1]
FEED = [p for i, p in enumerate(FEED) if p != FEED[i - 1]]   # drop repeated points (equal widths)

# ---- HFSS model --------------------------------------------------------------------------
from ansys.aedt.core import Hfss  # noqa: E402

hfss = Hfss(project="Vivaldi_extended", design="Vivaldi_microstrip_fed_ext", solution_type="Modal", new_desktop=True)
m = hfss.modeler
m.model_units = "mm"

# Design variables (swept ones first). Flare: y(t) = W_slot/2 + (W_aperture/2 - W_slot/2) * shape(t), t in [0, 1]
hfss["R_taper"], hfss["W_aperture"], hfss["L_slot"] = f"{R_TAPER}", f"{W_APERTURE}mm", f"{L_SLOT}mm"
hfss["L_board"], hfss["W_slot"], hfss["x_slot0"] = f"{L_BOARD}mm", f"{W_SLOT}mm", f"{X_CAV + D_CAV}mm"
hfss["x_throat"], hfss["L_flare"] = "x_slot0 + L_slot", "L_board - x_throat"
hfss["fin_mouth"], hfss["W_board"] = f"{FIN_MOUTH}mm", "W_aperture + 2*fin_mouth"   # board follows the aperture
if USE_DIR:
    hfss["dir_len"], hfss["dir_w"], hfss["dir_gap0"] = f"{DIR_LEN}mm", f"{DIR_W}mm", f"{DIR_GAP0}mm"
    hfss["dir_sp"], hfss["dir_margin"] = f"{DIR_SP}mm", f"{DIR_MARGIN}mm"
if USE_EXT:
    hfss["ext_tip"] = f"{EXT_TIP}mm"
    hfss["L_ext"] = (f"dir_gap0 + {N_DIR - 1}*dir_sp + dir_w/2 + dir_margin" if USE_DIR else f"{L_EXT}mm")
if USE_SLOTS:
    hfss["ws_w"] = f"{SLOT_W}mm"
    hfss["slot_shift"], hfss["slot_scale"] = "0", "1"
    for n in SLOT_LS:
        hfss[n], hfss[f"f_{n}"] = f"{SLOT_LS[n]}mm", f"{SLOT_FRAC[n]}"
FLARE_Y = "W_slot/2 + (W_aperture/2 - W_slot/2)*(exp(R_taper*L_flare*_t/1mm) - 1)/(exp(R_taper*L_flare/1mm) - 1)"


def sheet(xyz, name):
    return m.create_polyline(xyz, cover_surface=True, close_surface=True, name=name)


mat = hfss.materials.add_material("Substrate_FR4")
mat.permittivity, mat.dielectric_loss_tangent = EPS_R, TAN_D
sub = m.create_box([0, "-W_board/2", 0], ["L_board", "W_board", f"{T_SUB}mm"], name="Substrate", material="Substrate_FR4")
if USE_EXT:         # bare substrate beyond the mouth (x > L_board), joined to the board
    if EXT_SHAPE == "rect":
        ext = m.create_box(["L_board", "-W_board/2", 0], ["L_ext", "W_board", f"{T_SUB}mm"], name="SubstrateExt",
                           material="Substrate_FR4")
    else:
        ext = m.create_polyline([["L_board", "-W_board/2", 0], ["L_board + L_ext", "-ext_tip/2", 0],
                                 ["L_board + L_ext", "ext_tip/2", 0], ["L_board", "W_board/2", 0]],
                                cover_surface=True, close_surface=True, name="SubstrateExt")
        m.sweep_along_vector(ext, [0, 0, f"{T_SUB}mm"])
        ext.material_name = "Substrate_FR4"
    m.unite([sub, ext])

# Top metal: ground minus (cavity + slotline + flare)
ground = m.create_rectangle("XY", [0, "-W_board/2", T_SUB], ["L_board", "W_board"], name="Ground")
cavity = m.create_circle("XY", [X_CAV_C, 0, T_SUB], D_CAV / 2, name="Cavity")
slot = m.create_rectangle("XY", [X_CAV_C, "-W_slot/2", T_SUB], [f"x_throat - {X_CAV_C}mm", "W_slot"], name="Slotline")
z = f"{T_SUB}mm"
flare = m.create_equationbased_curve("x_throat + L_flare*_t", FLARE_Y, z, 0, 1, num_points=0, name="Flare")
lower = m.create_equationbased_curve("x_throat + L_flare*_t", f"-({FLARE_Y})", z, 0, 1, num_points=0, name="FlareLow")
mouth = m.create_polyline([["L_board", "W_aperture/2", z], ["L_board", "-W_aperture/2", z]], name="FlareMouth")
throat = m.create_polyline([["x_throat", "-W_slot/2", z], ["x_throat", "W_slot/2", z]], name="FlareThroat")
m.unite([flare, mouth, lower, throat])                         # 4 wires -> one closed loop
m.cover_lines(flare.name)
m.unite([cavity, slot, flare])
m.subtract(ground, cavity, keep_originals=False)

if USE_SLOTS:       # rectangular slots cut in from the outer edge (0.5 mm overshoot so the cut is clean), top and bottom
    cuts = []
    for name in SLOT_LS:
        x0, d = f"x_throat + (f_{name} + slot_shift)*L_flare - ws_w/2", f"{name}*slot_scale"
        cuts.append(m.create_rectangle("XY", [x0, f"W_board/2 - {d}", z], ["ws_w", f"{d} + 0.5mm"], name=f"Slot_{name}_top"))
        cuts.append(m.create_rectangle("XY", [x0, "-W_board/2 - 0.5mm", z], ["ws_w", f"{d} + 0.5mm"], name=f"Slot_{name}_bot"))
    m.subtract(ground, cuts, keep_originals=False)

metal = [ground]
if USE_DIR:         # copper director strips on the top layer of the extension, centred on the axis
    dirs = [m.create_rectangle("XY", [f"L_board + dir_gap0 + {i}*dir_sp - dir_w/2", "-dir_len/2", z], ["dir_w", "dir_len"],
                               name=f"Director{i + 1}") for i in range(N_DIR)]
    for d in dirs:
        d.color = (200, 160, 60)
    metal += dirs

# Bottom metal: stepped microstrip + radial stub
strip = sheet([[x, y, 0] for x, y in FEED], "Feed")
m.unite([strip, sheet([[x, y, 0] for x, y in stub(X_FEED)], "Stub")])
ground.color, strip.color = (200, 160, 60), (30, 110, 180)
if USE_COPPER:
    hfss.assign_finite_conductivity([o.name for o in metal + [strip]], material="copper", name="Metal")
else:
    hfss.assign_perfecte_to_sheets([o.name for o in metal + [strip]], name="Metal")

# 50-ohm lumped port on the back edge (y-z plane, x = 0), strip (z = 0) to ground (z = T_SUB)
y0, y1 = Y_RUN - W_MS / 2, Y_RUN + W_MS / 2
port = sheet([[0, y0, 0], [0, y1, 0], [0, y1, T_SUB], [0, y0, T_SUB]], "PortSheet")
hfss.lumped_port(assignment=port.name, create_port_sheet=False, integration_line=[[0, Y_RUN, 0], [0, Y_RUN, T_SUB]],
                 impedance=50, name="P1", renormalize=True)
hfss.create_open_region(frequency=f"{F_LO}GHz", boundary="Radiation")

# Broadband adaptive setup, dense S-parameter sweep, discrete sweep with fields, far-field spheres
setup = hfss.create_setup("Setup1", Frequency=f"{F_HI}GHz", MaximumPasses=MAX_PASSES, MaxDeltaS=MAX_DELTA_S,
                          MinimumConvergedPasses=2)
setup.enable_adaptive_setup_broadband(f"{F_LO}GHz", f"{F_HI}GHz", MAX_PASSES, MAX_DELTA_S)
hfss.create_linear_count_sweep(setup.name, "GHz", F_LO - 1, F_HI + 1, num_of_freq_points=SWEEP_POINTS,
                               name="Sweep", sweep_type="Interpolating", save_fields=False)
hfss.create_linear_count_sweep(setup.name, "GHz", F_LO, F_HI, num_of_freq_points=round((F_HI - F_LO) / FIELD_STEP) + 1,
                               name="Fields", sweep_type="Discrete", save_fields=True)
hfss.insert_infinite_sphere(definition="Theta-Phi", theta_start=0, theta_stop=180, theta_step=FF_STEP,
                            phi_start=0, phi_stop=360, phi_step=FF_STEP, name="Sphere3D")
hfss.insert_infinite_sphere(definition="Theta-Phi", theta_start=-180, theta_stop=180, theta_step=1,
                            phi_start=0, phi_stop=90, phi_step=90, name="HplaneCut")
m.fit_all()
if SOLVE and not SWEEP:
    hfss.analyze(setup=setup.name)

# One-at-a-time parametric sweeps: S11, peak and endfire realized gain vs frequency, one trace per variation
for var in (SWEEPS if SWEEP == "all" else [SWEEP] if SWEEP else []):
    ps = hfss.parametrics.add(var, *SWEEPS[var], variation_type="LinearStep",
                              solution=f"{setup.name} : LastAdaptive", name=f"Sweep_{var}")
    ps.props["ProdOptiSetupDataV2"]["SaveFields"] = True       # far fields need the fields of every variation
    ps.update()
    if not SOLVE:
        continue
    ps.analyze()
    vary = {"Freq": ["All"], var: ["All"]}
    reports = [
        hfss.post.create_report("dB(S(P1,P1))", f"{setup.name} : Sweep", variations=vary,
                                primary_sweep_variable="Freq", plot_name=f"S11 vs {var}"),
        hfss.post.create_report("dB(PeakRealizedGain)", f"{setup.name} : Fields", variations=vary,
                                primary_sweep_variable="Freq", report_category="Antenna Parameters",
                                context="Sphere3D", plot_name=f"Peak realized gain vs {var}"),
        hfss.post.create_report("dB(RealizedGainTotal)", f"{setup.name} : Fields",
                                variations={**vary, "Theta": ["90deg"], "Phi": ["0deg"]}, primary_sweep_variable="Freq",
                                report_category="Far Fields", context="Sphere3D", plot_name=f"Endfire realized gain vs {var}"),
        hfss.post.create_report("dB(DirTotal)", f"{setup.name} : Fields",
                                variations={**vary, "Theta": ["90deg"], "Phi": ["0deg"]}, primary_sweep_variable="Freq",
                                report_category="Far Fields", context="Sphere3D", plot_name=f"Endfire directivity vs {var}"),
    ]
    for rep in reports:
        hfss.post.export_report_to_csv(os.path.dirname(hfss.project_file), rep.plot_name)
hfss.save_project()