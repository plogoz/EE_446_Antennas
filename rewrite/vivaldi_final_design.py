# File name: vivaldi_final_design.py
# Authors: Stav Shulman, Philippe Logoz, Cédric Zaugg

import math

F_LO, F_HI = 2.0, 7.0
EPS_R, TAN_D, T_SUB = 4.4, 0.02, 0.8
L_BOARD, W_BOARD = 200.0, 120.0
EDGE_MARGIN = 0.5
D_CAV, X_CAV = 34.6316563057927, 10.0
CROSS_TO_THROAT = 2.0
W_SLOT, W_APERTURE, R_TAPER = 0.4, 80.0, 0.015
W_MS, W_MS_X = 1.5294874914638221, 0.5489913004904644
W_SECT = [1.459794412191507, 1.2965481482491057, 1.0588021916025643,
          0.8200483044934282, 0.6444463082200844, 0.5489913004904644]
L_SECT = [9.143972002897831, 9.18729279652214, 9.258857710931682,
          9.344282104546465, 9.415616011124929, 9.456311003834356]
FEED_OFFSET = None
BEND_SECTION = 3
MS_OVERSHOOT = 1.0
STUB_LEN, A_STUB, STUB_TILT, STUB_CLEARANCE, N_STUB = 9.456311003834356, 90.0, 25.0, 1.0, 16
STUB_DX = -0.174
USE_COPPER = True
T_CU = 0.035

USE_SLOTS = True
SLOT_F = {"ls1": 2.0, "ls2": 3.5, "ls3": 6.0}
SLOT_FRAC = {"ls1": 0.25, "ls2": 0.45, "ls3": 0.68}
SLOT_EPS_EFF = (EPS_R + 1) / 2
SLOT_LS = {n: round(300 / (f * math.sqrt(SLOT_EPS_EFF)) / 4, 2) for n, f in SLOT_F.items()}
SLOT_W = 4.0
SLOT_CLEARANCE = 2.0

X_CAV_C = X_CAV + D_CAV / 2
HALF, TILT = math.radians(A_STUB / 2), math.radians(STUB_TILT)
Y_APEX = MS_OVERSHOOT - (W_MS_X / 2) / math.tan(HALF)
R_STUB = -Y_APEX * math.cos(TILT) + math.sqrt(STUB_LEN**2 - (Y_APEX * math.sin(TILT))**2)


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
X_FEED = X_CAV + D_CAV + FEED_OFFSET
L_SLOT = FEED_OFFSET + CROSS_TO_THROAT
X_THROAT = X_CAV + D_CAV + L_SLOT


def flare_y(x):
    """Flare half-width (mm) at board position x: same exponential as FLARE_Y below."""
    l_flare = L_BOARD - X_THROAT
    return W_SLOT / 2 + (W_APERTURE / 2 - W_SLOT / 2) * (math.exp(R_TAPER * (x - X_THROAT)) - 1) / (math.exp(R_TAPER * l_flare) - 1)


if USE_SLOTS:
    l_flare = L_BOARD - X_THROAT
    for name, frac in SLOT_FRAC.items():
        xc = X_THROAT + frac * l_flare
        x0, x1 = xc - SLOT_W / 2, xc + SLOT_W / 2
        tip = W_BOARD / 2 - SLOT_LS[name]
        if x0 <= X_THROAT or x1 >= L_BOARD or tip - flare_y(x1) < SLOT_CLEARANCE:
            raise ValueError(f"slot {name} leaves the flare or comes within {SLOT_CLEARANCE} mm of its edge: "
                             f"reduce its depth")

k = BEND_SECTION - 1
wb, lb = W_SECT[k], L_SECT[k]
Y_RUN = W_SLOT / 2 - sum(L_SECT[k + 1:]) - lb / 2
CUT = 2 * wb * (0.52 + 0.65 * math.exp(-1.35 * wb / T_SUB))
xs = [0.0, X_FEED - lb / 2 - sum(L_SECT[:k])]
for l in L_SECT[:k]:
    xs.append(xs[-1] + l)
xs.append(X_FEED)
ys = [Y_RUN, Y_RUN + lb / 2]
for l in L_SECT[k + 1:]:
    ys.append(ys[-1] + l)
ys.append(max(MS_OVERSHOOT, ys[-1]))
h = list(zip(xs, xs[1:], [W_MS] + W_SECT[:k + 1]))
v = list(zip(ys, ys[1:], W_SECT[k:] + [W_MS_X]))
bottom = [[x, Y_RUN - w / 2] for x0, x1, w in h for x in (x0, x1)]
right = [[X_FEED + w / 2, y] for y0, y1, w in v for y in (y0, y1)]
top = [[x, Y_RUN + w / 2] for x0, x1, w in h for x in (x0, x1)]
left = [[X_FEED - w / 2, y] for y0, y1, w in v for y in (y0, y1)]
bottom[-1][0], right[0][1] = X_FEED + wb / 2 - CUT, Y_RUN - wb / 2 + CUT
top[-1][0], left[0][1] = X_FEED - wb / 2, Y_RUN + wb / 2
FEED = bottom + right + left[::-1] + top[::-1]
FEED = [p for i, p in enumerate(FEED) if p != FEED[i - 1]]

from ansys.aedt.core import Hfss  # noqa: E402

hfss = Hfss(project="Vivaldi_final_design", design="final_design", solution_type="Modal", new_desktop=True)
m = hfss.modeler
m.model_units = "mm"

hfss["R_taper"], hfss["W_aperture"], hfss["L_slot"] = f"{R_TAPER}", f"{W_APERTURE}mm", f"{L_SLOT}mm"
hfss["L_board"], hfss["W_slot"], hfss["x_slot0"] = f"{L_BOARD}mm", f"{W_SLOT}mm", f"{X_CAV + D_CAV}mm"
hfss["x_throat"], hfss["L_flare"] = "x_slot0 + L_slot", "L_board - x_throat"
if USE_SLOTS:
    hfss["W_board"], hfss["ws_w"] = f"{W_BOARD}mm", f"{SLOT_W}mm"
    for n in SLOT_LS:
        hfss[n], hfss[f"f_{n}"] = f"{SLOT_LS[n]}mm", f"{SLOT_FRAC[n]}"
FLARE_Y = "W_slot/2 + (W_aperture/2 - W_slot/2)*(exp(R_taper*L_flare*_t/1mm) - 1)/(exp(R_taper*L_flare/1mm) - 1)"


def sheet(xyz, name):
    return m.create_polyline(xyz, cover_surface=True, close_surface=True, name=name)


mat = hfss.materials.add_material("Substrate_FR4")
mat.permittivity, mat.dielectric_loss_tangent = EPS_R, TAN_D
m.create_box([-EDGE_MARGIN, -W_BOARD / 2 - EDGE_MARGIN, 0], [L_BOARD + 2 * EDGE_MARGIN, W_BOARD + 2 * EDGE_MARGIN, T_SUB],
             name="Substrate", material="Substrate_FR4")

ground = m.create_rectangle("XY", [0, -W_BOARD / 2, T_SUB], [L_BOARD, W_BOARD], name="Ground")
cavity = m.create_circle("XY", [X_CAV_C, 0, T_SUB], D_CAV / 2, name="Cavity")
slot = m.create_rectangle("XY", [X_CAV_C, "-W_slot/2", T_SUB], [f"x_throat - {X_CAV_C}mm", "W_slot"], name="Slotline")
z = f"{T_SUB}mm"
flare = m.create_equationbased_curve("x_throat + L_flare*_t", FLARE_Y, z, 0, 1, num_points=0, name="Flare")
lower = m.create_equationbased_curve("x_throat + L_flare*_t", f"-({FLARE_Y})", z, 0, 1, num_points=0, name="FlareLow")
mouth = m.create_polyline([["L_board", "W_aperture/2", z], ["L_board", "-W_aperture/2", z]], name="FlareMouth")
throat = m.create_polyline([["x_throat", "-W_slot/2", z], ["x_throat", "W_slot/2", z]], name="FlareThroat")
m.unite([flare, mouth, lower, throat])
m.cover_lines(flare.name)
m.unite([cavity, slot, flare])
m.subtract(ground, cavity, keep_originals=False)

if USE_SLOTS:
    cuts = []
    for name in SLOT_LS:
        x0, d = f"x_throat + f_{name}*L_flare - ws_w/2", name
        cuts.append(m.create_rectangle("XY", [x0, f"W_board/2 - {d}", z], ["ws_w", f"{d} + 0.5mm"], name=f"Slot_{name}_top"))
        cuts.append(m.create_rectangle("XY", [x0, "-W_board/2 - 0.5mm", z], ["ws_w", f"{d} + 0.5mm"], name=f"Slot_{name}_bot"))
    m.subtract(ground, cuts, keep_originals=False)

strip = sheet([[x, y, 0] for x, y in FEED], "Feed")
m.unite([strip, sheet([[x, y, 0] for x, y in stub(X_FEED)], "Stub")])
ground.color, strip.color = (200, 160, 60), (30, 110, 180)
if USE_COPPER:
    m.sweep_along_vector(ground, [0, 0, T_CU])
    m.sweep_along_vector(strip, [0, 0, -T_CU])
    ground.material_name = strip.material_name = "copper"
else:
    hfss.assign_perfecte_to_sheets([ground.name, strip.name], name="Metal")

y0, y1 = Y_RUN - W_MS / 2, Y_RUN + W_MS / 2
port = sheet([[0, y0, 0], [0, y1, 0], [0, y1, T_SUB], [0, y0, T_SUB]], "PortSheet")
hfss.lumped_port(assignment=port.name, create_port_sheet=False, integration_line=[[0, Y_RUN, 0], [0, Y_RUN, T_SUB]],
                 impedance=50, name="P1", renormalize=True)
hfss.create_open_region(frequency=f"{F_LO}GHz", boundary="Radiation")

m.fit_all()
hfss.save_project()
