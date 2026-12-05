#!/usr/bin/env python3
"""Figure 2 - the three model architectures.

A SCHEMATIC: it has no data inputs. The dimension annotations ("7 x 256") are
structural facts of the architectures, not measured quantities, so there is no
data file to read.

LAYOUT. Each column is laid out by distributing ONE uniform gap between its
boxes, computed from the column's own box heights and its top and bottom
bounds. The manuscript figure placed boxes by hand and panel C's last gap came
out at 4 px against 22-23 px elsewhere, which left no room for the final
arrowhead to draw. A computed uniform gap makes that failure impossible.

No model code-names appear here or anywhere in this package.

Run:  python fig2_architectures.py         ->  Fig2.pdf, Fig2.tif
"""
import os

import style as st
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

PX_W, PX_H = 810, 470
W = st.FULL
S = W / PX_W
H = PX_H * S                                     # 4.352 in

TOP_Y = 74           # top edge of the first box in every column
OUT_Y = (406, 443)   # the output box, aligned across all three columns
BANNER_Y = 58


def ix(p):          return p * S
def iy(p):          return (PX_H - p) * S
def ih(p0, p1):     return (p1 - p0) * S


# ---- the three columns ------------------------------------------------------
# (x0, x1, banner, [(height_px, style, [lines], dim_or_None), ...], output_text)
COL_A = (42, 229, "Antigen processing", [
    (36, st.INPUT,   ["15-residue window"],      None),
    (37, st.LEARNED, ["1,397 sequence features"], None),
    (37, st.LEARNED, ["gradient-boosted trees"], None),
], "P(excised)")

COL_B = (314, 501, "HLA-DQ presentation", [
    (47, st.INPUT,   ["peptide"],                      "13–25 aa"),
    (47, st.INPUT,   ["ESM-2 650M, frozen"],           "15 × 1280"),
    (47, st.LEARNED, ["Conv1d, width 9, 256 filters"], "7 × 256"),
    (48, st.POOL,    ["max per filter over registers"], "1 × 256"),
    (37, st.LEARNED, ["MLP 512 / 256 / 128"],          None),
], "P(presented)")

# panel C's first two rows are a pair of side-by-side boxes
COL_C_SPLIT = [
    (47, [(st.INPUT,   ["peptide"], "13–25 aa"),
          (st.INPUT,   ["groove"],  "34 residues")]),
    (47, [(st.LEARNED, ["Conv1d encoder"], "7 × 256"),
          (st.LEARNED, ["ESM-2 mean-pool"], "1280 → 64")]),
]
COL_C = (573, 786, "Allotype-resolved", [
    (47, None, None, None),                 # placeholder: split row 1
    (47, None, None, None),                 # placeholder: split row 2
    (47, st.LEARNED, ["groove joined to every register"], "7 × 320"),
    (48, st.LEARNED, ["shared head, score per register"], "7"),
    (48, st.POOL,    ["log-sum-exp over registers"],      "1"),
], "P(presented | allotype)")
SPLIT_GUTTER = 16    # px between the two boxes of a split row

# ---- colour key -------------------------------------------------------------
# "computed stage" rather than "learned layer": blue also carries panel A's
# "1,397 sequence features" (feature extraction) and panel C's "groove joined
# to every register" (a concatenation), neither of which is learned. The box
# labels already say which stages are learned, so the vaguer word costs nothing
# and avoids a claim the figure does not support.
KEY = [(st.INPUT,   "input / frozen"),
       (st.LEARNED, "computed stage"),
       (st.POOL,    "pooling"),
       (st.OUTPUT,  "output")]
KEY_Y = 458          # px, centre of the strip
KEY_SW = (15, 10)    # swatch width, height in px
KEY_PAD = 6          # px between swatch and its label
KEY_SEP = 30         # px between one entry and the next


def uniform_gap(heights, top, bottom):
    """One gap, equal everywhere, that places `heights` between top and bottom."""
    return (bottom - top - sum(heights)) / len(heights)


def box(ax, x0, x1, y0, y1, fill, edge, lines, dim, bold=False):
    ax.add_patch(FancyBboxPatch(
        (ix(x0), iy(y1)), ix(x1 - x0), ih(y0, y1),
        boxstyle="round,pad=0,rounding_size=0.04", linewidth=0.9,
        facecolor=fill, edgecolor=edge, zorder=2))
    cx = (x0 + x1) / 2
    if dim is None:
        ax.text(ix(cx), iy((y0 + y1) / 2), lines[0], ha="center", va="center",
                fontsize=st.PT_SMALL, fontweight="bold" if bold else "normal",
                color=st.INK, zorder=3)
    else:
        ax.text(ix(cx), iy(y0 + (y1 - y0) * 0.38), lines[0], ha="center",
                va="center", fontsize=st.PT_SMALL,
                fontweight="bold" if bold else "normal", color=st.INK, zorder=3)
        ax.text(ix(cx), iy(y0 + (y1 - y0) * 0.74), dim, ha="center",
                va="center", fontsize=st.PT_SMALL, color=st.MUTED, zorder=3)


def down(ax, x, y0, y1):
    """A downward connector. y0/y1 are px; the arrowhead needs ~8 px of gap."""
    ax.add_patch(FancyArrowPatch(
        (ix(x), iy(y0)), (ix(x), iy(y1)), arrowstyle="-|>",
        mutation_scale=7.0, linewidth=0.9, color=st.MUTED,
        shrinkA=0, shrinkB=0, zorder=1))


def draw_column(ax, col, split=None):
    x0, x1, banner, rows, out_text = col
    cx = (x0 + x1) / 2
    heights = [r[0] for r in rows] + [OUT_Y[1] - OUT_Y[0]]
    gap = uniform_gap(heights, TOP_Y, OUT_Y[1])

    y = TOP_Y
    centres = []
    for i, (h, sty, lines, dim) in enumerate(rows):
        if sty is None:                              # split row
            sh, pair = split[i]
            half = (x1 - x0 - SPLIT_GUTTER) / 2
            for j, (psty, plines, pdim) in enumerate(pair):
                bx0 = x0 + j * (half + SPLIT_GUTTER)
                box(ax, bx0, bx0 + half, y, y + h, *psty, plines, pdim)
            centres.append(("split", y, y + h, half))
        else:
            box(ax, x0, x1, y, y + h, *sty, lines, dim,
                bold=(sty is st.POOL))
            centres.append(("full", y, y + h, None))
        y += h + gap

    box(ax, x0, x1, OUT_Y[0], OUT_Y[1], *st.OUTPUT, [out_text], None, bold=True)

    # connectors
    for i, (kind, by0, by1, half) in enumerate(centres):
        nxt = centres[i + 1][1] if i + 1 < len(centres) else OUT_Y[0]
        if kind == "split":
            nkind = centres[i + 1][0] if i + 1 < len(centres) else "full"
            if nkind == "split":
                for j in range(2):
                    sx = x0 + j * (half + SPLIT_GUTTER) + half / 2
                    down(ax, sx, by1, nxt)
            else:                                     # two lanes merge
                for j in range(2):
                    sx = x0 + j * (half + SPLIT_GUTTER) + half / 2
                    ax.plot([ix(sx), ix(sx), ix(cx)],
                            [iy(by1), iy(by1 + gap * 0.45), iy(by1 + gap * 0.45)],
                            color=st.MUTED, lw=0.9, solid_joinstyle="miter",
                            zorder=1)
                down(ax, cx, by1 + gap * 0.45, nxt)
        else:
            down(ax, cx, by1, nxt)

    ax.text(ix(x0), iy(BANNER_Y), f"({banner_letter(col)})", ha="left",
            va="center", fontsize=st.PT_PANEL, fontweight="bold", color=st.INK)
    ax.text(ix(x0 + 36), iy(BANNER_Y), banner, ha="left", va="center",
            fontsize=st.PT_LABEL, fontweight="bold", color=st.LEARNED[1])
    return gap


_LETTERS = {}


def banner_letter(col):
    return _LETTERS[col[0]]


def draw_key(ax):
    """One horizontal strip of four swatches, centred under the columns."""
    r = ax.figure.canvas.get_renderer()
    widths = []
    for _, label in KEY:
        t = ax.text(0, -99, label, fontsize=st.PT_SMALL)
        widths.append(t.get_window_extent(renderer=r).width
                      / ax.figure.dpi / S)
        t.remove()
    total = (sum(widths) + len(KEY) * (KEY_SW[0] + KEY_PAD)
             + (len(KEY) - 1) * KEY_SEP)
    x = (PX_W - total) / 2
    for ((fill, edge), label), wdt in zip(KEY, widths):
        ax.add_patch(FancyBboxPatch(
            (ix(x), iy(KEY_Y + KEY_SW[1] / 2)), ix(KEY_SW[0]),
            ih(0, KEY_SW[1]),
            boxstyle="round,pad=0,rounding_size=0.02", linewidth=0.9,
            facecolor=fill, edgecolor=edge, zorder=3))
        ax.text(ix(x + KEY_SW[0] + KEY_PAD), iy(KEY_Y), label, ha="left",
                va="center", fontsize=st.PT_SMALL, color=st.INK, zorder=3)
        x += KEY_SW[0] + KEY_PAD + wdt + KEY_SEP


def main():
    st.use()
    fig, ax = st.canvas(W, H)
    for letter, col in (("A", COL_A), ("B", COL_B), ("C", COL_C)):
        _LETTERS[col[0]] = letter
    gaps = {}
    gaps["A"] = draw_column(ax, COL_A)
    gaps["B"] = draw_column(ax, COL_B)
    gaps["C"] = draw_column(ax, COL_C, split=COL_C_SPLIT)

    draw_key(ax)

    files = st.save(fig, "Fig2", OUT)
    print("wrote:", {k: os.path.basename(v) for k, v in files.items()})
    print("data inputs: none (schematic)")
    for k in "ABC":
        print(f"  column {k}: uniform gap {gaps[k]:.1f} px "
              f"({'arrowhead fits' if gaps[k] >= 8 else 'TOO TIGHT'})")
    print(f"min font {st.PT_SMALL} pt")
    st.check("Fig2", OUT, W, H)


if __name__ == "__main__":
    main()
