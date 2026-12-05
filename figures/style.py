#!/usr/bin/env python3
"""provides the shared PLOS figure style and a deterministic save() that writes each figure at exactly its declared size."""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as _fm                              # noqa: E402
import matplotlib.pyplot as plt                                    # noqa: E402
from PIL import Image                                              # noqa: E402

FULL = 7.5
MAX_H = 9.75
DPI = 600

PT_SMALL, PT_BODY, PT_LABEL, PT_PANEL = 8, 9, 10, 12

INPUT   = ("#fafcfe", "#a1a3a5")
LEARNED = ("#edf3f8", "#476781")
POOL    = ("#faecdb", "#b2945f")
OUTPUT  = ("#e7f4eb", "#6e927d")

INK, MUTED, FAINT = "#1a1a1a", "#555b63", "#9aa3ad"

COMPARATOR = {"MixMHC2pred-2.0": "#0072b2",
              "NetMHCIIpan-4.1": "#d55e00",
              "NetMHCIIpan-4.3": "#009e73"}
MIMIQ = "#2f3b47"
FLOOR = "#bcc4cc"

DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH = "#2a78d6", "#f0efec", "#e34948"

_SANS = [f for f in ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans",
                     "DejaVu Sans")
         if f in {x.name for x in _fm.fontManager.ttflist}]


def use():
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
