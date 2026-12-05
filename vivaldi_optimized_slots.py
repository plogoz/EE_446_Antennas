# File name: vivaldi_optimized_slots.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg
"""
Simplified rewrite of vivaldi_hfss.py: builds the microstrip-fed Vivaldi antenna in HFSS (all dimensions in mm).
No checks, no preview, no post-processing: open the design in HFSS to inspect it.
Feed sizing (substrate, slot width, cavity, Chebyshev transformer, stub length) comes from code_python/sizing.py.
Flare: exponential through the throat (W_SLOT/2) and the aperture (W_APERTURE/2), opening rate R_TAPER (1/mm),
drawn by HFSS as exact equation-based curves. R_taper, W_aperture and L_slot are HFSS design variables:
set SWEEP to run an Optimetrics sweep of one of them (or "all") and get S11 and gain reports + CSV per variation.
Be on EPFL's VPN, and use Python 3.12.
"""
import contextlib
import io
import math
import os
import runpy

with contextlib.redirect_stdout(io.StringIO()):     # sizing.py prints its summary
    R = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_python", "sizing.py"))["res"]

SOLVE = False               # True: run the analysis after building
SWEEP = None                # None, "R_taper", "W_aperture", "L_slot", "slot_shift", "slot_scale" or "all" (one-at-a-time sweeps, needs SOLVE)

# ---- design parameters (mm, GHz) ---------------------------------------------------------
F_LO, F_HI = 2.0, 7.0
EPS_R, TAN_D, T_SUB = R["eps_r"], 0.02, R["h"] * 1e3            # FR4 substrate
L_BOARD, W_BOARD = 200.0, 120.0
D_CAV, X_CAV = R["D_cav"] * 1e3, 10.0                         # cavity diameter, board back edge -> cavity
CROSS_TO_THROAT = 2.0                                          # strip crossing -> flare throat
W_SLOT, W_APERTURE, R_TAPER = R["Ws"] * 1e3, 80.0, 0.015        # 0.03 de base
W_MS, W_MS_X = R["W50"] * 1e3, R["Wm"] * 1e3                   # 50-ohm width, width where the strip crosses the slot
W_SECT = [w * 1e3 for w in R["Wn"]]                            # Chebyshev section widths (50 ohm side first)
L_SECT = [l * 1e3 for l in R["Ln"]]                            # Chebyshev section lengths
FEED_OFFSET = None          # cavity edge -> strip centre line; None = closest position allowed by STUB_CLEARANCE
BEND_SECTION = 3            # Chebyshev section (1 = 50-ohm side) whose middle holds the 90-degree mitered bend
MS_OVERSHOOT = 1.0          # strip end past the slot centre
STUB_LEN, A_STUB, STUB_TILT, STUB_CLEARANCE, N_STUB = R["R_stub"] * 1e3, 90.0, 25.0, 1.0, 16
STUB_DX = -0.174            # stub apex shift along x from the strip centre line (aligns a stub edge with the strip end)
USE_COPPER, MAX_PASSES, MAX_DELTA_S = True, 15, 0.02
SWEEP_POINTS, FIELD_STEP, FF_STEP = 701, (1.0 if SWEEP else 0.5), 2   # coarser field sweep when sweeping

# ---- edge slots (after Liu, Zhu, Zhou, "Improved design of Vivaldi antenna with loading resistance") -----------
# Three rectangular slots cut in from the outer edge of each fin, mirrored top/bottom, to raise low-frequency gain.
# Placement follows the paper's layout relative to the flare, not the board edge: each slot centre sits at a fraction
# of the flare length measured from the throat (paper: slot group spans about 25-68 % of the flare).
# Depths are electrical, not copied: each slot is about a quarter of the effective wavelength at a choke frequency
# spread across the band (eps_eff ~ (eps_r + 1)/2 for a slot on the board edge), longest nearest the throat as in
# the paper. These are a starting point: sweep "slot_shift" (moves the group along the flare) and "slot_scale"
# (multiplies all depths), then refine.
USE_SLOTS = True
SLOT_F = {"ls1": 2.0, "ls2": 3.5, "ls3": 6.0}                          # choke frequency of each slot (GHz)
SLOT_FRAC = {"ls1": 0.25, "ls2": 0.45, "ls3": 0.68}                    # slot centre, fraction of flare from throat
SLOT_EPS_EFF = (EPS_R + 1) / 2
SLOT_LS = {n: round(300 / (f * math.sqrt(SLOT_EPS_EFF)) / 4, 2) for n, f in SLOT_F.items()}   # depth (mm), lambda_eff/4
SLOT_W = 4.0                                                           # slot width (mm)
SLOT_SHIFT_RANGE = (-0.15, 0.15, 0.05)                                 # slot_shift sweep (fraction of flare length)
SLOT_SCALE_RANGE = (0.6, 1.4, 0.2)                                     # slot_scale sweep (start, stop, step)
SLOT_CLEARANCE = 2.0                                                   # min metal between a slot tip and the flare edge

# ---- derived geometry --------------------------------------------------------------------
X_CAV_C = X_CAV + D_CAV / 2
HALF, TILT = math.radians(A_STUB / 2), math.radians(STUB_TILT)
Y_APEX = MS_OVERSHOOT - (W_MS_X / 2) / math.tan(HALF)          # stub apex, just inside the strip end
R_STUB = -Y_APEX * math.cos(TILT) + math.sqrt(STUB_LEN**2 - (Y_APEX * math.sin(TILT))**2)  # STUB_LEN from the crossing


def stub(x):
    """Radial stub polygon for a strip centred on x: apex at (x + STUB_DX, Y_APEX), fanning towards +y, tilted towards +x."""
    x += STUB_DX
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


def flare_y(x):
    """Flare half-width (mm) at board position x: same exponential as FLARE_Y below."""
    l_flare = L_BOARD - X_THROAT
    return W_SLOT / 2 + (W_APERTURE / 2 - W_SLOT / 2) * (math.exp(R_TAPER * (x - X_THROAT)) - 1) / (math.exp(R_TAPER * l_flare) - 1)


if USE_SLOTS:       # every slot must stay on the flare and clear of its edge over the whole shift/scale sweep
    l_flare = L_BOARD - X_THROAT
    for name, frac in SLOT_FRAC.items():
        for shift in (SLOT_SHIFT_RANGE[0], 0.0, SLOT_SHIFT_RANGE[1]):
            xc = X_THROAT + (frac + shift) * l_flare
            x0, x1 = xc - SLOT_W / 2, xc + SLOT_W / 2
            tip = W_BOARD / 2 - SLOT_LS[name] * SLOT_SCALE_RANGE[1]
            if x0 <= X_THROAT or x1 >= L_BOARD or tip - flare_y(x1) < SLOT_CLEARANCE:
                raise ValueError(f"slot {name} (shift {shift:+.2f}) leaves the flare or comes within "
                                 f"{SLOT_CLEARANCE} mm of its edge: reduce its depth, the scale range or the shift range")


# Sweep ranges (start, stop, step): valid by construction (aperture < board, strip stays on the uniform slot)
SWEEPS = {"R_taper": ("0.01", "0.07", "0.01"), "W_aperture": ("50mm", "110mm", "10mm"),
          "L_slot": (f"{L_SLOT}mm", f"{L_SLOT + 12}mm", "3mm")}
if USE_SLOTS:
    SWEEPS["slot_shift"] = tuple(str(v) for v in SLOT_SHIFT_RANGE)
    SWEEPS["slot_scale"] = tuple(str(v) for v in SLOT_SCALE_RANGE)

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

hfss = Hfss(project="Vivaldi", design="Vivaldi_microstrip_fed", solution_type="Modal", new_desktop=True)
m = hfss.modeler
m.model_units = "mm"

# Design variables (swept ones first). Flare: y(t) = W_slot/2 + (W_aperture/2 - W_slot/2) * shape(t), t in [0, 1]
hfss["R_taper"], hfss["W_aperture"], hfss["L_slot"] = f"{R_TAPER}", f"{W_APERTURE}mm", f"{L_SLOT}mm"
hfss["L_board"], hfss["W_slot"], hfss["x_slot0"] = f"{L_BOARD}mm", f"{W_SLOT}mm", f"{X_CAV + D_CAV}mm"
hfss["x_throat"], hfss["L_flare"] = "x_slot0 + L_slot", "L_board - x_throat"
if USE_SLOTS:
    hfss["W_board"], hfss["ws_w"] = f"{W_BOARD}mm", f"{SLOT_W}mm"
    hfss["slot_shift"], hfss["slot_scale"] = "0", "1"
    for n in SLOT_LS:
        hfss[n], hfss[f"f_{n}"] = f"{SLOT_LS[n]}mm", f"{SLOT_FRAC[n]}"
FLARE_Y = "W_slot/2 + (W_aperture/2 - W_slot/2)*(exp(R_taper*L_flare*_t/1mm) - 1)/(exp(R_taper*L_flare/1mm) - 1)"


def sheet(xyz, name):
    return m.create_polyline(xyz, cover_surface=True, close_surface=True, name=name)


mat = hfss.materials.add_material("Substrate_FR4")
mat.permittivity, mat.dielectric_loss_tangent = EPS_R, TAN_D
m.create_box([0, -W_BOARD / 2, 0], [L_BOARD, W_BOARD, T_SUB], name="Substrate", material="Substrate_FR4")

# Top metal: ground minus (cavity + slotline + flare)
ground = m.create_rectangle("XY", [0, -W_BOARD / 2, T_SUB], [L_BOARD, W_BOARD], name="Ground")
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

# Bottom metal: stepped microstrip + radial stub
strip = sheet([[x, y, 0] for x, y in FEED], "Feed")
m.unite([strip, sheet([[x, y, 0] for x, y in stub(X_FEED)], "Stub")])
ground.color, strip.color = (200, 160, 60), (30, 110, 180)
if USE_COPPER:
    hfss.assign_finite_conductivity([ground.name, strip.name], material="copper", name="Metal")
else:
    hfss.assign_perfecte_to_sheets([ground.name, strip.name], name="Metal")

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
    ]
    for rep in reports:
        hfss.post.export_report_to_csv(os.path.dirname(hfss.project_file), rep.plot_name)
hfss.save_project()