# File name: gerber_antenna.py
"""
Generates the ACI (EPFL) manufacturing files of the Vivaldi antenna of vivaldi_final_design.py.

Needs numpy and matplotlib. Put it next to vivaldi_final_design.py: the geometry (all the
parameters and the derived feed / stub / flare / slots) is read from that file, so the HFSS model and the Gerbers
cannot drift apart. HFSS itself is not needed.

Board: FR4, 2 layers, 0.8 mm, 35 um copper (ACI standard stock).
ACI rules for 35 um copper (min trace / space 150 um, copper-outline 300 um) were checked for this geometry
(narrowest copper 0.55 mm strip, narrowest gap 0.4 mm slotline, copper 0.5 mm from the outline): re-check them if you shrink anything.
 Files written to ./gerber (ACI naming, Protel extensions):
    Vivaldi.gtl   top copper       ground plane with cavity, slotline, flare and edge slots
    Vivaldi.gbl   bottom copper    stepped microstrip + radial stub
    Vivaldi.gts   top solder mask  (dark = opening)
    Vivaldi.gbs   bottom solder mask
    Vivaldi.gm1   outline
    Vivaldi.drl   Excellon 2 drill file with header (no holes in this design)
    Vivaldi_top_1to1.pdf, Vivaldi_bottom_1to1.pdf   layout of each side at scale 1:1 (A4 landscape), with
                  registration targets: print both, turn the bottom sheet over and lay it on the top one, targets on targets
    Vivaldi_order_notes.txt, Vivaldi_ACI.zip
Gerber coordinates: origin = lower-left corner of the outline, x to the right, y up, both copper layers drawn as seen
from the top (usual CAD convention, the fab mirrors the bottom layer itself). ACI does not do silkscreen.

No EPFL logo: the order notes ask ACI NOT to add it (write it in the "Remarques" field of the order form too).

Run (from the project folder, with vivaldi_final_design.py next to this file):
    uv add numpy matplotlib      # once
    uv run gerber_antenna.py                   # files written to ./gerber
"""
import argparse
import math
import os
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN_FILE = os.path.join(HERE, "vivaldi_final_design.py")

NAME = "Vivaldi"
COPPER_UM = 35                                  # ordered copper thickness (um), written in the PDFs and the order notes
SOLDERMASK = "none"                             # "none": no mask (opening = whole board, same as the HFSS model), "cover": mask everywhere
TARGET_OFFSET, TARGET_SIZE, TARGET_LINE = 8.0, 6.0, 0.15  # registration targets on the PDFs: distance outside the outline, circle diameter, line width (mm)
FLARE_POINTS, CIRCLE_SEGMENTS = 600, 720        # polygon resolution of the flare curves and of the cavity circle

# ---- geometry from the HFSS design file ------------------------------------------------------------------------
_MARK = "# ---- HFSS model"
_src = open(DESIGN_FILE, encoding="utf-8").read()
if _MARK not in _src:
    raise SystemExit(f"marker '{_MARK}' not found in {DESIGN_FILE}")
G = {"__name__": "vivaldi_geometry", "__file__": DESIGN_FILE}
exec(compile(_src.split(_MARK)[0], DESIGN_FILE, "exec"), G)      # parameters + derived geometry only, no HFSS import

L_BOARD, W_BOARD, MARGIN = G["L_BOARD"], G["W_BOARD"], G["EDGE_MARGIN"]
BW, BH = L_BOARD + 2 * MARGIN, W_BOARD + 2 * MARGIN              # outline size
OX, OY = MARGIN, W_BOARD / 2 + MARGIN                            # design coordinates -> outline coordinates


def to_board(pts):
    return [(x + OX, y + OY) for x, y in pts]


# ---- copper shapes (design coordinates, mm) ------------------------------------------------------------------------
def top_copper():
    """Ground plane outline as ONE polygon: board rectangle minus cavity, slotline, flare and edge slots.
    The cut-outs all open onto the board edge, so the copper is a single simply connected polygon (no holes)."""
    x_th, hs, r = G["X_THROAT"], G["W_SLOT"] / 2, G["D_CAV"] / 2
    cx, w2, flare_y = G["X_CAV_C"], W_BOARD / 2, G["flare_y"]
    notches = []
    if G["USE_SLOTS"]:
        for n, frac in G["SLOT_FRAC"].items():
            xc = x_th + frac * (L_BOARD - x_th)
            notches.append((xc - G["SLOT_W"] / 2, xc + G["SLOT_W"] / 2, G["SLOT_LS"][n]))
        notches.sort()
    xs = [x_th + (L_BOARD - x_th) * i / FLARE_POINTS for i in range(FLARE_POINTS + 1)]   # throat -> mouth
    p = [(0, -w2)]                                                     # bottom edge, left to right, with the edge slots
    for x0, x1, d in notches:
        p += [(x0, -w2), (x0, -w2 + d), (x1, -w2 + d), (x1, -w2)]
    p += [(L_BOARD, -w2)]
    p += [(x, -flare_y(x)) for x in reversed(xs)]                      # mouth -> throat, lower flare edge
    a0 = math.asin(hs / r)                                             # slotline meets the cavity circle at +-a0
    p += [(cx + r * math.cos(a0), -hs)]
    n_arc = math.ceil(CIRCLE_SEGMENTS * (2 * math.pi - 2 * a0) / (2 * math.pi))
    p += [(cx + r * math.cos(-a0 - (2 * math.pi - 2 * a0) * i / n_arc),
           r * math.sin(-a0 - (2 * math.pi - 2 * a0) * i / n_arc)) for i in range(1, n_arc)]   # round the back of the cavity
    p += [(cx + r * math.cos(a0), hs)]
    p += [(x, flare_y(x)) for x in xs] + [(L_BOARD, w2)]               # throat -> mouth, upper flare edge
    for x0, x1, d in reversed(notches):                                # top edge, right to left
        p += [(x1, w2), (x1, w2 - d), (x0, w2 - d), (x0, w2)]
    p += [(0, w2)]
    return p


def bottom_copper():
    """Stepped microstrip and radial stub: two overlapping dark regions (Gerber merges overlapping dark objects)."""
    return [[tuple(q) for q in G["FEED"]], [tuple(q) for q in G["stub"](G["X_FEED"])]]


# ---- file writers --------------------------------------------------------------------------------------------------
def _c(v):
    return str(int(round(v * 1e6)))                                       # FSLAX46: 6 decimals, mm


def _region(pts):
    pts = list(pts)
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    lines = ["G36*", f"X{_c(pts[0][0])}Y{_c(pts[0][1])}D02*"]
    lines += [f"X{_c(x)}Y{_c(y)}D01*" for x, y in pts[1:]] + [f"X{_c(pts[0][0])}Y{_c(pts[0][1])}D01*", "G37*"]
    return lines


def write_gerber(path, comment, seq):
    """seq: list of (polarity, points): 'D' = dark (copper / opening), 'C' = clear. Painter's order, as in RS-274X."""
    lines = [f"G04 {comment}*", "%FSLAX46Y46*%", "%MOMM*%", "G01*", "G75*", "%LPD*%"]
    pol = "D"
    for p, pts in seq:
        if p != pol:
            lines.append(f"%LP{p}*%")
            pol = p
        lines += _region(pts)
    lines.append("M02*")
    open(path, "w", newline="\n").write("\n".join(lines) + "\n")


def write_outline(path):
    pts = [(0, 0), (BW, 0), (BW, BH), (0, BH), (0, 0)]
    lines = [f"G04 {NAME} board outline, centre line of the routing*", "%FSLAX46Y46*%", "%MOMM*%", "%ADD10C,0.100*%",
             "G01*", "G75*", "%LPD*%", "D10*", f"X{_c(0)}Y{_c(0)}D02*"]
    lines += [f"X{_c(x)}Y{_c(y)}D01*" for x, y in pts[1:]] + ["M02*"]
    open(path, "w", newline="\n").write("\n".join(lines) + "\n")


def write_drill(path):
    lines = ["M48", f"; {NAME} drill file: no holes (the cavity is etched copper, not a drilled hole)", "FMAT,2", "METRIC,TZ", "%", "M30"]
    open(path, "w", newline="\n").write("\n".join(lines) + "\n")


def targets():
    """Registration targets (board coordinates, mm), outside the outline. The set is symmetric about the vertical
    centre line x = BW/2, so the mirrored bottom sheet, turned over, puts every target on its twin of the top sheet.
    The extra target below the middle of the board sits only on the lower edge: it stops the sheets being matched
    upside down (rotated 180 degrees)."""
    d = TARGET_OFFSET
    return [(-d, -d), (BW + d, -d), (BW + d, BH + d), (-d, BH + d), (BW / 2, -d)]


def write_pdf(path, seq, mirror, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, PathPatch, Rectangle
    from matplotlib.path import Path
    pw, ph = 297.0, 210.0                                                 # A4 landscape, 1 data unit = 1 mm on paper
    x0, y0 = (pw - BW) / 2, (ph - BH) / 2                                 # page position of the board's lower-left corner
    fig = plt.figure(figsize=(pw / 25.4, ph / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-x0, pw - x0)
    ax.set_ylim(-y0, ph - y0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), BW, BH, fc="white", ec="0.35", lw=0.6))
    for pol, pts in seq:
        a = np.array(pts, float)
        if mirror:
            a[:, 0] = BW - a[:, 0]
        a = np.vstack([a, a[0]])
        codes = [Path.MOVETO] + [Path.LINETO] * (len(a) - 2) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(a, codes), fc="black" if pol == "D" else "white", ec="none", lw=0))
    lw = TARGET_LINE / 25.4 * 72                                          # line width in points
    for tx, ty in targets():                                              # symmetric set: identical on both sheets
        r, arm = TARGET_SIZE / 2, TARGET_SIZE * 0.8
        ax.add_patch(Circle((tx, ty), r, fc="none", ec="black", lw=lw))
        ax.plot([tx - arm, tx + arm], [ty, ty], color="black", lw=lw, solid_capstyle="butt")
        ax.plot([tx, tx], [ty - arm, ty + arm], color="black", lw=lw, solid_capstyle="butt")
    ax.plot([0, 100], [-y0 + 12] * 2, color="black", lw=lw * 2, solid_capstyle="butt")   # scale check
    ax.text(50, -y0 + 14, "100 mm (print at 100 %, no 'fit to page')", ha="center", va="bottom", fontsize=7)
    fig.text(0.5, 0.95, f"{NAME}  -  {title}  -  scale 1:1  -  board {BW:g} x {BH:g} mm, FR4 0.8 mm, {COPPER_UM} um Cu",
             ha="center", va="center", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


# ---- main ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "gerber"), help="output folder")
    ap.add_argument("--soldermask", choices=["none", "cover"], default=SOLDERMASK)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f = lambda ext: os.path.join(a.out, f"{NAME}.{ext}")

    top = [("D", to_board(top_copper()))]
    bot = [("D", to_board(p)) for p in bottom_copper()]
    full = [(0, 0), (BW, 0), (BW, BH), (0, BH)]
    mask = [("D", full)] if a.soldermask == "none" else []
    write_gerber(f("gtl"), f"{NAME} top copper {COPPER_UM}um", top)
    write_gerber(f("gbl"), f"{NAME} bottom copper {COPPER_UM}um", bot)
    write_gerber(f("gts"), f"{NAME} top solder mask ({a.soldermask})", mask)
    write_gerber(f("gbs"), f"{NAME} bottom solder mask ({a.soldermask})", mask)
    write_outline(f("gm1"))
    write_drill(f("drl"))
    write_pdf(os.path.join(a.out, f"{NAME}_top_1to1.pdf"), top, False, "TOP side (seen from above)")
    write_pdf(os.path.join(a.out, f"{NAME}_bottom_1to1.pdf"), bot, True, "BOTTOM side (seen from below)")

    notes = os.path.join(a.out, f"{NAME}_order_notes.txt")
    open(notes, "w", encoding="utf-8").write(
        f"ACI order notes - {NAME}\n"
        f"Material: FR4, 2 layers, 0.8 mm, copper {COPPER_UM} um\n"
        f"Board: {BW:g} x {BH:g} mm (ACI 'Medium' size, 228 x 230 mm max)\n"
        f"Files: .gtl top, .gbl bottom, .gts/.gbs solder mask ({'no mask: whole face open, bare copper' if a.soldermask == 'none' else 'mask everywhere'}), "
        f".gm1 outline, .drl (no holes), PDF 1:1 of both sides\n"
        f"Finish: choose in the order form (tin, ENIG, EPIG ...); bare copper tarnishes\n"
        f"EPFL logo: DO NOT ADD the EPFL logo (no logo on this board, it would disturb the antenna)\n"
        f"Ask ACI: copper to outline is {MARGIN:g} mm (rule 0.3 mm); etch compensation of the 0.4 mm slotline and 0.55 mm strip\n")

    zpath = os.path.join(a.out, f"{NAME}_ACI.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(a.out)):
            if fn != os.path.basename(zpath):
                z.write(os.path.join(a.out, fn), fn)
    print(f"Written to {a.out}: " + ", ".join(sorted(os.listdir(a.out))))


if __name__ == "__main__":
    main()