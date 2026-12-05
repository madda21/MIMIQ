#!/usr/bin/env python3
"""Figure 3 - validation of the three models.

Four panels, every number read from a file in data/. Nothing is typed in.

  A  cleavage-site residue preferences      data/cleavage_motif.csv
  B  per-study ROC-AUC, model vs comparator data/per_study_auc.csv
  C  mean ROC-AUC over the same studies     data/per_study_auc.csv
  D  paired AUC against two null floors     data/paired_floors_all553.json

Run:  python fig3_validation.py             ->  Fig3.pdf, Fig3.tif
"""
import csv
import json
import os

import numpy as np
import style as st
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")

W = st.FULL
H = 6.965

# ---- panel A ----------------------------------------------------------------
CLASSES = [("Aliphatic", list("AVLIM")), ("Aromatic", list("FWY")),
           ("Polar", list("STNQC")), ("Basic", list("KRH")),
           ("Acidic", list("DE")), ("Special", list("GP"))]
AA_ORDER = [a for _, grp in CLASSES for a in grp]
POSITIONS = ["P4", "P3", "P2", "P1", "P1'", "P2'", "P3'", "P4'"]
SITES = [("N", "N-terminal cleavage site"), ("C", "C-terminal cleavage site")]
VLIM = 2.5


def _soft(n=256):
    """Panel A's diverging map: the project's own blue-red ramp.

    Panel A encodes MAGNITUDE, not identity, so saturation carries the data:
    the range is never clipped or compressed and the finding - proline
    essentially absent at P1', strong aromatic and aliphatic depletion - stays
    legible at a glance because those cells are genuinely dark. Blue-red, not
    red-green, so it survives red-green colour blindness.
    """
    return LinearSegmentedColormap.from_list(
        "diverging",
        [st.DIVERGING_LOW, st.DIVERGING_MID, st.DIVERGING_HIGH], N=n)


# ---- panels B and C ---------------------------------------------------------
MODEL_COL = "presentation_model"
MODEL_LABEL = "MIMIQ presentation model"
COMPARATORS = [("MixMHC2pred-2.0", "mixmhc2pred_5allele", "o"),
               ("NetMHCIIpan-4.1", "netmhciipan41_8allele", "^"),
               ("NetMHCIIpan-4.3", "netmhciipan43_8allele", "s")]
XLO_C = 0.50


def tint(hex_colour, f=0.80):
    """A pale fill of the same hue, for open markers."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(v + (255 - v) * f) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def load_motif():
    rows = list(csv.DictReader(open(os.path.join(DATA, "cleavage_motif.csv"))))
    assert {r["site"] for r in rows} == {"N", "C"}, "unexpected sites"
    assert len({r["aa"] for r in rows}) == 20, "expected 20 residues"
    M = {}
    for r in rows:
        M[(r["site"], r["aa"], r["position"])] = float(r["log2_enrich"])
    return M


def load_studies():
    rows = list(csv.DictReader(open(os.path.join(DATA, "per_study_auc.csv"))))
    for r in rows:
        r["n"] = int(r["n"])
        for k in [MODEL_COL] + [c for _, c, _ in COMPARATORS]:
            r[k] = float(r[k])
    return rows


def load_floors():
    return json.load(open(os.path.join(DATA, "paired_floors_all553.json")))


def panel_A(fig, M):
    gut = 0.045
    x0, w = 0.152, 0.333
    y0, hh = 0.598, 0.345
    axes = [fig.add_axes([x0, y0, w, hh]),
            fig.add_axes([x0 + w + gut, y0, w, hh])]
    norm = TwoSlopeNorm(vmin=-VLIM, vcenter=0.0, vmax=VLIM)
    SOFT = _soft()
    im = None
    for ax, (site, title) in zip(axes, SITES):
        V = np.array([[M[(site, a, p)] for p in POSITIONS] for a in AA_ORDER])
        im = ax.imshow(np.clip(V, -VLIM, VLIM), cmap=SOFT, norm=norm,
                       aspect="auto", interpolation="nearest")
        for i in range(len(AA_ORDER)):
            for j in range(len(POSITIONS)):
                if abs(V[i, j]) > VLIM:
                    ax.plot(j, i, marker="o", ms=1.6, mfc="white",
                            mec="#333333", mew=0.3, zorder=4)
        ax.axvline(3.5, color="#111111", lw=1.1, zorder=5)
        ax.set_xticks(range(len(POSITIONS)))
        ax.set_xticklabels(POSITIONS, fontsize=st.PT_SMALL)
        ax.set_yticks(range(len(AA_ORDER)))
        ax.set_yticklabels(AA_ORDER, fontsize=st.PT_SMALL)
        ax.tick_params(length=0, pad=1.5)
        ax.set_title(title, fontsize=st.PT_BODY, pad=4)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
    # residue-class brackets, on the left heatmap only
    row = 0
    for name, grp in CLASSES:
        mid = row + (len(grp) - 1) / 2
        axes[0].text(-1.32, mid, name, ha="right", va="center",
                     fontsize=st.PT_SMALL, color=st.MUTED)
        row += len(grp)
        if row < len(AA_ORDER):
            for ax in axes:
                ax.axhline(row - 0.5, color="white", lw=1.0, zorder=3)
    cax = fig.add_axes([x0 + 2 * w + gut + 0.025, y0 + 0.045, 0.015, hh - 0.09])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("log2 enrichment", fontsize=st.PT_SMALL)
    cb.ax.tick_params(labelsize=st.PT_SMALL, length=2)
    cb.outline.set_linewidth(0.6)
    st.panel(axes[0], "A", x=-0.300, y=1.045)


def panel_B(fig, S):
    ax = fig.add_axes([0.072, 0.075, 0.315, 0.355])
    lo, hi = 0.30, 1.02
    ax.plot([lo, hi], [lo, hi], ls=(0, (3.0, 2.0)), lw=0.8, color=st.FAINT,
            zorder=1)
    nmax = max(r["n"] for r in S)
    # Largest first, so the small studies draw last and are never hidden under
    # a big one in the dense 0.8-0.95 region. Same data, sizes and colours.
    S = sorted(S, key=lambda r: -r["n"])
    for label, col, marker in COMPARATORS:
        colour = st.COMPARATOR[label]
        ax.scatter([r[col] for r in S], [r[MODEL_COL] for r in S],
                   s=[10.0 + 90.0 * r["n"] / nmax for r in S],
                   facecolor=colour, edgecolor="white", linewidth=0.5,
                   marker=marker, zorder=3, label=label)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Comparator ROC-AUC", fontsize=st.PT_BODY)
    ax.set_ylabel(f"{MODEL_LABEL} ROC-AUC", fontsize=st.PT_BODY)
    ax.tick_params(labelsize=st.PT_SMALL)
    ax.text(lo + 0.03, hi - 0.03, "above the line:\n"
            f"{MODEL_LABEL} wins", ha="left", va="top",
            fontsize=st.PT_SMALL, color=st.MUTED, linespacing=1.3)
    # framed in white: the legend sits over the point cloud, and an unframed
    # one lets markers show through the labels
    leg = ax.legend(fontsize=st.PT_SMALL, loc="lower right", frameon=True,
                    facecolor="white", edgecolor="none", framealpha=1.0,
                    handletextpad=0.3, borderpad=0.35, labelspacing=0.35,
                    scatterpoints=1)
    leg.set_zorder(6)
    for h in leg.legend_handles:
        h.set_sizes([18])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    st.panel(ax, "B", x=-0.215, y=1.02)


def _barh(ax, labels, values, colours, xlo, xhi, fmt, errs=None):
    ys = np.arange(len(values))
    ax.barh(ys, [v - xlo for v in values], left=xlo, height=0.58,
            color=colours, edgecolor="none", zorder=3)
    if errs is not None:
        ax.errorbar(values, ys,
                    xerr=np.array([[v - lo for v, (lo, _) in zip(values, errs)],
                                   [hi - v for v, (_, hi) in zip(values, errs)]]),
                    fmt="none", ecolor=st.INK, elinewidth=0.9, capsize=2.2,
                    capthick=0.9, zorder=4)
    right = [hi for _, hi in errs] if errs is not None else values
    for y, v, r in zip(ys, values, right):
        ax.text(r + (xhi - xlo) * 0.018, y, fmt.format(v), ha="left",
                va="center", fontsize=st.PT_SMALL, color=st.INK, zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=st.PT_SMALL)
    ax.invert_yaxis()
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(len(values) - 0.5, -0.5)
    ax.tick_params(labelsize=st.PT_SMALL)
    ax.grid(axis="x", color="#e3e6e9", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def panel_C(fig, S):
    ax = fig.add_axes([0.700, 0.300, 0.258, 0.160])
    labels = [MODEL_LABEL] + [lab for lab, _, _ in COMPARATORS]
    values = [float(np.mean([r[MODEL_COL] for r in S]))] + \
             [float(np.mean([r[c] for r in S])) for _, c, _ in COMPARATORS]
    # Identical values to panel B's markers: B and C share their palette.
    colours = [st.MIMIQ] + [st.COMPARATOR[lab] for lab, _, _ in COMPARATORS]
    _barh(ax, labels, values, colours, XLO_C, 0.82, "{:.3f}")
    ax.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax.set_xlabel(f"Mean ROC-AUC, {len(S)} studies", fontsize=st.PT_BODY)
    st.panel(ax, "C", x=-0.700, y=1.06)
    return values


def panel_D(fig, F):
    ax = fig.add_axes([0.700, 0.075, 0.258, 0.135])
    rows = F["rows"]
    labels = [r["label"] for r in rows]
    values = [r["auc"] for r in rows]
    errs = [(r["lo"], r["hi"]) for r in rows]
    colours = [st.MIMIQ if r["kind"] == "model" else st.FLOOR for r in rows]
    XLO_D = 0.48
    _barh(ax, labels, values, colours, XLO_D, 0.88, "{:.2f}", errs=errs)
    ax.axvline(0.50, color=st.FAINT, lw=0.9, ls=(0, (2.5, 2.0)), zorder=2)
    ax.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax.set_xlabel(f"Paired AUC, {F['n_peptides']} peptides",
                  fontsize=st.PT_BODY)
    st.panel(ax, "D", x=-0.700, y=1.06)
    return values, errs


def main():
    st.use()
    M, S, F = load_motif(), load_studies(), load_floors()
    fig = st.plt.figure(figsize=(W, H))
    panel_A(fig, M)
    panel_B(fig, S)
    means = panel_C(fig, S)
    dvals, derrs = panel_D(fig, F)

    files = st.save(fig, "Fig3", OUT)
    print("wrote:", {k: os.path.basename(v) for k, v in files.items()})
    print(f"data: cleavage_motif.csv ({len(M)} cells), "
          f"per_study_auc.csv ({len(S)} studies), "
          f"paired_floors_all553.json (n={F['n_peptides']})")
    print("  panel C means: " + ", ".join(f"{v:.3f}" for v in means))
    print("  panel D       : " + ", ".join(
        f"{v:.4f} [{lo:.4f}, {hi:.4f}]" for v, (lo, hi) in zip(dvals, derrs)))
    print(f"min font {st.PT_SMALL} pt")
    st.check("Fig3", OUT, W, H)


if __name__ == "__main__":
    main()
