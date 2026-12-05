#!/usr/bin/env python3
"""Shared style for the three MIMIQ paper figures.

PLOS constraints this enforces:
  width   7.5 in (full page) for all three figures
  fonts   8-12 pt AT FINAL SIZE; nothing below 8
  raster  TIFF, 600 dpi, LZW, RGB, no alpha
Output is written at EXACTLY the declared figure size: no bbox_inches="tight",
because a tight box changes the final width and so changes the effective point
size of every label.

Determinism: save() omits the PDF CreationDate and writes the TIFF through a
fixed-dpi PNG buffer, so two runs of the same script produce identical bytes.
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as _fm                              # noqa: E402
import matplotlib.pyplot as plt                                    # noqa: E402
from PIL import Image                                              # noqa: E402

# ---- geometry ---------------------------------------------------------------
FULL = 7.5          # PLOS full-page width, inches
MAX_H = 9.75        # PLOS maximum height
DPI = 600

# ---- type -------------------------------------------------------------------
PT_SMALL, PT_BODY, PT_LABEL, PT_PANEL = 8, 9, 10, 12

# ---- schematic palette ------------------------------------------------------
# Measured off the manuscript's own Figure 2 (see README). Semantic, fixed
# meaning across every schematic: fill first, edge second.
INPUT   = ("#fafcfe", "#a1a3a5")   # input, or a frozen / not-trained-here block
LEARNED = ("#edf3f8", "#476781")   # a layer whose weights are learned here
POOL    = ("#faecdb", "#b2945f")   # a pooling / reduction step
OUTPUT  = ("#e7f4eb", "#6e927d")   # the quantity the model emits

INK, MUTED, FAINT = "#1a1a1a", "#555b63", "#9aa3ad"

# ---- data palette -----------------------------------------------------------
# One colour per comparator, fixed across panels so a reader can carry identity
# from the scatter to the bars. Hues match those measured in the manuscript's
# panel B (blue ~210 deg, orange ~15 deg, green ~150 deg); the exact values are
# the project's CVD-checked palette rather than the raster's anti-aliased edges.
# Okabe-Ito: every pair stays distinguishable under protanopia, deuteranopia
# and tritanopia. Panels B and C use these IDENTICAL values, so a reader
# carries identity straight from the scatter to the bars.
COMPARATOR = {"MixMHC2pred-2.0": "#0072b2",   # blue
              "NetMHCIIpan-4.1": "#d55e00",   # vermillion
              "NetMHCIIpan-4.3": "#009e73"}   # bluish green
MIMIQ = "#2f3b47"     # near-black slate: distinct from all three, and reads
                      # as the subject of the figure rather than a category
FLOOR = "#bcc4cc"     # neutral grey for the two null floors

# Panel A's diverging ramp, for a signed log2 ratio. Blue-red rather than
# red-green, so it survives red-green colour blindness; grey-white midpoint
# marks zero.
DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH = "#2a78d6", "#f0efec", "#e34948"

_SANS = [f for f in ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans",
                     "DejaVu Sans")
         if f in {x.name for x in _fm.fontManager.ttflist}]


def use():
    """Apply the shared rcParams. Returns the font family actually resolved."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": _SANS,
        "font.size": PT_BODY,
        "axes.labelsize": PT_BODY,
        "axes.titlesize": PT_LABEL,
        "xtick.labelsize": PT_SMALL,
        "ytick.labelsize": PT_SMALL,
        "legend.fontsize": PT_SMALL,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "ps.fonttype": 3,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    })
    return _SANS[0] if _SANS else None


def canvas(width, height):
    """A figure whose data coordinates ARE inches, origin bottom-left."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    return fig, ax


def panel(ax, letter, x=-0.085, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=PT_PANEL, fontweight="bold", color=INK)


def save(fig, stem, outdir):
    """Write <stem>.pdf and <stem>.tif at exactly the figure's declared size.

    Deterministic: no CreationDate in the PDF, fixed dpi for the TIFF.
    """
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, stem)

    fig.savefig(base + ".pdf", format="pdf", dpi=DPI,
                metadata={"CreationDate": None, "Producer": "", "Creator": ""})

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    im = Image.open(buf)
    if im.mode in ("RGBA", "LA", "P"):
        flat = Image.new("RGB", im.size, "white")
        flat.paste(im, mask=im.split()[-1] if im.mode in ("RGBA", "LA") else None)
        im = flat
    im = im.convert("RGB")
    im.save(base + ".tif", format="TIFF", compression="tiff_lzw",
            dpi=(DPI, DPI))
    plt.close(fig)
    return {"pdf": base + ".pdf", "tif": base + ".tif"}


def check(stem, outdir, want_w, want_h):
    """Assert the deliverables meet the journal's mechanical requirements."""
    base = os.path.join(outdir, stem)
    im = Image.open(base + ".tif")
    dx, dy = (float(v) for v in im.info.get("dpi", (0, 0)))
    w_in, h_in = im.size[0] / dx, im.size[1] / dy
    checks = [
        ("format", im.format, im.format == "TIFF"),
        ("mode", im.mode, im.mode == "RGB"),
        ("dpi", f"{dx:.0f}", 300 <= dx <= 600),
        ("width in", f"{w_in:.3f}", abs(w_in - want_w) < 0.02),
        ("height in", f"{h_in:.3f}", abs(h_in - want_h) < 0.02),
        ("height <= 9.75", f"{h_in:.2f}", h_in <= MAX_H),
        ("compression", im.info.get("compression", "?"),
         im.info.get("compression") == "tiff_lzw"),
    ]
    print(f"--- {stem}")
    ok = True
    for name, val, good in checks:
        print(f"   {name:16s} {str(val):>10s}  {'OK' if good else 'FAIL'}")
        ok &= bool(good)
    return ok

