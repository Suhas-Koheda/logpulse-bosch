"""Shared helpers for the apps/servers/mobile log EDA.

- mask_template(): approximate "template" of a log message by masking variable parts
  (IPs, hex ids, paths, numbers ...). This is a cheap stand-in for a real log parser
  such as Drain: it tells us roughly how many distinct message *shapes* exist.
- plotting style (reference palette from the dataviz skill, static PNG output).
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------- masking
_MASKS = [
    (re.compile(r"https?://\S+"), "<URL>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b"), "<MAC>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"(?<![\w.])(?:/[\w.\-@]+)+/?"), "<PATH>"),
    (re.compile(r"\b(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{6,}\b"), "<HEX>"),
    (re.compile(r"\b[\w.\-]+\.(?:com|net|org|cn|hk|edu|jp|ru|io|de|uk|info|biz)(?::\d+)?\b"), "<HOST>"),
    (re.compile(r"[-+]?\d+(?:\.\d+)?"), "<NUM>"),
]
_SPACES = re.compile(r"\s+")


def mask_template(msg: str) -> str:
    s = msg
    for rx, tok in _MASKS:
        s = rx.sub(tok, s)
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- plotting
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
GRAY = "#9c9c9c"


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "font.family": "DejaVu Sans",
        "figure.dpi": 110,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
    })


def suptitle(fig, title, subtitle=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 0.955, subtitle, ha="left", va="top", fontsize=9, color=INK2)
