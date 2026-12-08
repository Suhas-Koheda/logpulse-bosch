"""Shared matplotlib style (reference palette from the dataviz skill)."""
import matplotlib.pyplot as plt

C_NORMAL = "#257de0"   # categorical slot 1 (blue)  -> normal / baseline
C_ANOM = "#f47230"     # categorical slot 2 (orange) -> anomalous / labeled
C_THIRD = "#00b894"    # categorical slot 3 (aqua)
C_INK = "#191919"
C_INK2 = "#666666"
C_GRID = "#e7e7e7"
C_AXIS = "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": C_AXIS, "axes.labelcolor": C_INK2, "axes.titlesize": 10.5,
        "axes.titlecolor": C_INK, "axes.labelsize": 9, "xtick.color": C_INK2, "ytick.color": C_INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": C_GRID,
        "grid.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 8, "font.family": "DejaVu Sans", "lines.linewidth": 2,
    })
