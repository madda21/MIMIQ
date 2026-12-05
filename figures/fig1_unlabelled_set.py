#!/usr/bin/env python3
"""Figure 1 - construction of the unlabelled (protein-derived negative) set.

A SCHEMATIC: it has no data inputs. Nothing in it is a measured quantity, so
there is no data file to read; every number below is a layout coordinate.

Geometry is expressed in the manuscript figure's own pixel frame (1043 x 541)
and converted by one scale factor, so the drawing is the approved layout rather
than a fresh set of choices.

Run:  python fig1_unlabelled_set.py        ->  Fig1.pdf, Fig1.tif
"""
import os

import style as st
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

PX_W, PX_H = 1043, 541
W = st.FULL
S = W / PX_W
H = PX_H * S                                     # 3.890 in


def ix(p):          return p * S
def iy(p):          return (PX_H - p) * S
def ih(p0, p1):     return (p1 - p0) * S


# ---- palette, measured off the manuscript figure ---------------------------
C_BAR, C_BAR_E = "#ecece8", "#a9a9a2"
C_LIG, C_FLANK = "#7fa8ce", "#bcd3e8"
C_MASK, C_KEPT, C_SHORT = "#dcdcd8", "#a9d1a0", "#c8d8c3"
C_BAD, C_INK, C_MUTE = "#bf5a50", "#2e2e2b", "#5a5a54"
C_GUIDE, C_GUIDE_BAD = "#dededa", "#e8c3bf"
C_KEPT_E = "#4e8b33"

# ---- layout, in the figure's own pixel frame -------------------------------
PLOT_X0, PLOT_X1 = 202, 862
LBL_X = 180
PROTEIN_Y = (33, 55)
LIG_Y, RULE_Y = (102, 136), 119
LIGX = [(291, 347), (497, 553), (703, 759)]
ARROW_Y = 160
EXT_Y = (178, 210)
EXT = [(269, 369), (475, 575), (681, 781)]
MASK_Y = (256, 289)
SHORT = [(202, 267), (783, 861)]
MASKED = [(269, 370), (475, 576), (680, 781)]
KEPT = [(372, 473), (578, 679)]
SHORT_TXT_Y = 306
SAMP_BAR_Y, SAMP_BOX_Y = (345, 353), (334, 365)
REJ_BAR_Y, REJ_BOX_Y = (412, 421), (400, 432)
REJ_DASH = [(420, 473), (578, 630)]
GAP = (473, 576)
INSET = (472, 455, 579, 495)
INSET_HALVES = [(474, 524), (527, 577)]
SEAM_X = 525.5
LEG_Y = (510, 528)
LEG = [(253, "known ligand", C_LIG), (400, "flank ±2", C_FLANK),
       (513, "masked", C_MASK), (622, "kept", C_KEPT)]
LEG_REJ_X, LEG_REJ_LBL = 707, "rejected"
DASH = (0, (2.6, 2.0))


def rect(ax, x0, y0, x1, y1, **kw):
    ax.add_patch(Rectangle((ix(x0), iy(y1)), ix(x1 - x0), ih(y0, y1), **kw))


def rowlabel(ax, ypair, bold, sub=None):
    cy = (ypair[0] + ypair[1]) / 2
    if sub is None:
        ax.text(ix(LBL_X), iy(cy), bold, ha="right", va="center",
                fontsize=st.PT_BODY, fontweight="bold", color=C_INK, zorder=5)
    else:
        ax.text(ix(LBL_X), iy(cy - 10), bold, ha="right", va="center",
                fontsize=st.PT_BODY, fontweight="bold", color=C_INK, zorder=5)
        ax.text(ix(LBL_X), iy(cy + 14), sub, ha="right", va="center",
                fontsize=st.PT_SMALL, color=C_MUTE, zorder=5)


def main():
    st.use()
    fig, ax = st.canvas(W, H)

    for b in (267.5, 370.5, 473.5, 576.5, 679.5, 782.5):
        ax.plot([ix(b)] * 2, [iy(MASK_Y[0]), iy(EXT_Y[1])], color=C_GUIDE,
                lw=0.6, ls=(0, (1.4, 1.6)), zorder=1)
    for b in (GAP[0] + 0.5, GAP[1] + 0.5):
        ax.plot([ix(b)] * 2, [iy(REJ_BOX_Y[0]), iy(MASK_Y[1])],
                color=C_GUIDE_BAD, lw=0.7, ls=(0, (1.4, 1.6)), zorder=1)

    # row 1 - the protein
    rect(ax, PLOT_X0, PROTEIN_Y[0], PLOT_X1, PROTEIN_Y[1], facecolor=C_BAR,
         edgecolor=C_BAR_E, linewidth=0.7, zorder=2)
    rowlabel(ax, PROTEIN_Y, "Protein")

    # row 2 - known DQ ligands
    ax.plot([ix(PLOT_X0), ix(PLOT_X1)], [iy(RULE_Y)] * 2, color=C_MUTE,
            lw=0.8, zorder=2)
    for s, e in LIGX:
        rect(ax, s, LIG_Y[0], e, LIG_Y[1], facecolor=C_LIG, edgecolor="none",
             zorder=3)
    rowlabel(ax, LIG_Y, "Known DQ ligands")

    # the +/- 2 aa extension arrows
    for s, e in EXT:
        for x0, x1 in ((s, s - 17), (e, e + 17)):
            ax.add_patch(FancyArrowPatch(
                (ix(x0), iy(ARROW_Y)), (ix(x1), iy(ARROW_Y)),
                arrowstyle="-|>", mutation_scale=5.0, linewidth=0.9,
                color=C_FLANK, shrinkA=0, shrinkB=0, zorder=3))

    # row 3 - extend
    ax.plot([ix(PLOT_X0), ix(PLOT_X1)],
            [iy((EXT_Y[0] + EXT_Y[1]) / 2)] * 2, color=C_MUTE, lw=0.8, zorder=2)
    for (s, e), (bs, be) in zip(EXT, LIGX):
        rect(ax, s, EXT_Y[0], e, EXT_Y[1], facecolor=C_FLANK,
             edgecolor="none", zorder=3)
        rect(ax, bs, EXT_Y[0], be, EXT_Y[1], facecolor=C_LIG,
             edgecolor="none", zorder=4)
    rowlabel(ax, EXT_Y, "Extend", "± 2 aa")

    # row 4 - mask, keep segments
    for s, e in MASKED:
        rect(ax, s, MASK_Y[0], e, MASK_Y[1], facecolor=C_MASK,
             edgecolor="none", zorder=2)
    for s, e in KEPT:
        rect(ax, s, MASK_Y[0], e, MASK_Y[1], facecolor=C_KEPT,
             edgecolor="none", zorder=3)
    for s, e in SHORT:
        rect(ax, s, MASK_Y[0], e, MASK_Y[1], facecolor=C_SHORT,
             edgecolor=C_BAD, linewidth=0.9, linestyle=DASH, zorder=3)
        ax.text(ix((s + e) / 2), iy(SHORT_TXT_Y), "too short", ha="center",
                va="top", fontsize=st.PT_SMALL, color=C_BAD, style="italic",
                zorder=4)
    rowlabel(ax, MASK_Y, "Mask", "keep segments")

    # row 5 - sample within one segment
    rect(ax, PLOT_X0, SAMP_BAR_Y[0], PLOT_X1, SAMP_BAR_Y[1], facecolor=C_MASK,
         edgecolor="none", zorder=2)
    for s, e in KEPT:
        ax.add_patch(FancyBboxPatch(
            (ix(s), iy(SAMP_BOX_Y[1])), ix(e - s), ih(*SAMP_BOX_Y),
            boxstyle="round,pad=0,rounding_size=0.035", facecolor=C_KEPT,
            edgecolor=C_KEPT_E, linewidth=0.8, zorder=3))
    rowlabel(ax, SAMP_BOX_Y, "Sample", "13–25 aa")

    # the rejected draw - a window spanning a masked gap
    rect(ax, PLOT_X0, REJ_BAR_Y[0], PLOT_X1, REJ_BAR_Y[1], facecolor=C_MASK,
         edgecolor="none", zorder=2)
    for s, e in KEPT:
        rect(ax, s, REJ_BOX_Y[0], e, REJ_BOX_Y[1], facecolor=C_KEPT,
             edgecolor="none", zorder=3)
    for s, e in REJ_DASH:
        rect(ax, s, REJ_BOX_Y[0], e, REJ_BOX_Y[1], facecolor="none",
             edgecolor=C_BAD, linewidth=1.0, linestyle=DASH, zorder=4)
    ax.text(ix(884), iy((REJ_BOX_Y[0] + REJ_BOX_Y[1]) / 2), "spans a gap",
            ha="left", va="center", fontsize=st.PT_SMALL, color=C_BAD, zorder=4)

    # the consequence - two ends abutting at a junction that never existed
    for (s, e), tip in zip(REJ_DASH, (INSET[0] + 28, INSET[2] - 28)):
        ax.add_patch(FancyArrowPatch(
            (ix((s + e) / 2), iy(REJ_BOX_Y[1] + 5)), (ix(tip), iy(INSET[1] - 4)),
            arrowstyle="-|>", mutation_scale=5.5, linewidth=0.8,
            linestyle=(0, (2.2, 1.8)), color=C_BAD, shrinkA=0, shrinkB=0,
            zorder=4))
    for s, e in INSET_HALVES:
        rect(ax, s, INSET[1], e, INSET[3], facecolor=C_KEPT, edgecolor="none",
             zorder=3)
    ax.plot([ix(SEAM_X)] * 2, [iy(INSET[3]), iy(INSET[1])], color=C_BAD,
            lw=1.2, zorder=5)
    rect(ax, INSET[0], INSET[1], INSET[2], INSET[3], facecolor="none",
         edgecolor=C_BAD, linewidth=1.0, linestyle=DASH, zorder=5)
    ax.text(ix(592), iy((INSET[1] + INSET[3]) / 2), "artificial junction",
            ha="left", va="center", fontsize=st.PT_SMALL, color=C_BAD, zorder=5)

    # legend - five categories, so colour is never the only cue
    ly0, ly1 = LEG_Y
    for x0, lab, col in LEG:
        rect(ax, x0, ly0, x0 + 19, ly1, facecolor=col, edgecolor="none",
             zorder=3)
        ax.text(ix(x0 + 25), iy((ly0 + ly1) / 2), lab, ha="left", va="center",
                fontsize=st.PT_SMALL, color=C_INK, zorder=4)
    ax.add_line(Line2D([ix(LEG_REJ_X), ix(LEG_REJ_X + 19)],
                       [iy((ly0 + ly1) / 2)] * 2, color=C_BAD, lw=1.3,
                       ls=(0, (2.4, 1.8)), zorder=3))
    ax.text(ix(LEG_REJ_X + 25), iy((ly0 + ly1) / 2), LEG_REJ_LBL, ha="left",
            va="center", fontsize=st.PT_SMALL, color=C_INK, zorder=4)

    files = st.save(fig, "Fig1", OUT)
    print("wrote:", {k: os.path.basename(v) for k, v in files.items()})
    print(f"data inputs: none (schematic)   min font {st.PT_SMALL} pt")
    st.check("Fig1", OUT, W, H)


if __name__ == "__main__":
    main()
