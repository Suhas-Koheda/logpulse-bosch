"""Shared chart style so every chart on the checkpoint page looks like one system."""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:   # headless pipeline runs write PNGs; notebooks keep their inline backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0c0d"
MUTED = "#5b636b"
GRID = "#d5dbe0"
ACCENT = "#d81e12"      # anomalies / the thing that matters
NEUTRAL = "#7b8794"     # normal / context series
SOFT = "#c3cad0"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.edgecolor": SOFT, "axes.labelcolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    })


def fig(w=8.0, h=3.6):
    apply()
    return plt.subplots(figsize=(w, h))


def save(f, path):
    f.savefig(path)
    plt.close(f)
