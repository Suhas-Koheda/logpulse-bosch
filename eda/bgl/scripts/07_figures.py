"""Figures for FINDINGS.md (max 6 PNGs).

Usage: python3 -P scripts/07_figures.py <BGL.parquet> <out_dir> <fig_dir>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pq, out, figd = sys.argv[1:4]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "figure.dpi": 130, "savefig.bbox": "tight", "legend.frameon": False})

df = pd.read_parquet(pq, columns=["ts_unix", "time", "is_alert", "label", "node", "midplane",
                                  "template_id", "content", "level"])
df["template_id"] = df["template_id"].astype(str)
inc = pd.read_csv(f"{out}/incidents_cat30.csv", parse_dates=["start"])

# ---- Fig 1: daily volume (non-alert vs alert) + daily incidents (two stacked panels, shared x) ----
day = df["time"].dt.floor("D")
d = pd.DataFrame({"non_alert": (~df.is_alert).groupby(day).sum(), "alert": df.is_alert.groupby(day).sum()})
d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"), fill_value=0)
di = inc.groupby(inc.start.dt.floor("D")).size().reindex(d.index, fill_value=0)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
a1.plot(d.index, d.non_alert.replace(0, np.nan), color=BLUE, lw=1.6, label="non-alert lines")
a1.plot(d.index, d.alert.replace(0, np.nan), color=ORANGE, lw=1.6, label="alert lines")
a1.set_yscale("log")
a1.set_ylim(0.7, 6e6)
a1.set_ylabel("log lines per day (log scale)")
a1.set_title("BGL: daily log volume is extremely bursty; alert lines come in a few huge storms")
for t, txt, y in [("2005-06-11", "TLB-error storm\n(1 node, 152k lines)", "alert"),
                  ("2005-07-09", "core-dump burst\n(non-alert, 382k lines)", "non_alert"),
                  ("2005-12-01", "interrupt-stats dump\n(non-alert)", "non_alert")]:
    ts = pd.Timestamp(t)
    a1.annotate(txt, (ts, d.loc[ts, y]), xytext=(8, 14), textcoords="offset points", fontsize=8,
                color=TXT2, va="bottom", arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
a1.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0), ncol=2)
a2.bar(di.index, di.values, width=0.8, color=ORANGE)
a2.set_ylabel("incidents / day")
a2.set_title("Distinct alert incidents per day (same category, 30-min gap)", fontsize=10)
a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.savefig(f"{figd}/fig1_daily_volume_and_incidents.png")
plt.close(fig)

# ---- Fig 2: template long tail ----
tv = df["template_id"].value_counts()
alert_t = df.groupby("template_id")["is_alert"].mean().reindex(tv.index)
rank = np.arange(1, len(tv) + 1)
fig, ax = plt.subplots(figsize=(8, 4.4))
m = alert_t.values >= 0.5
ax.scatter(rank[~m], tv.values[~m], s=14, color=BLUE, label="non-alert template", zorder=3)
ax.scatter(rank[m], tv.values[m], s=22, color=ORANGE, label="alert template", zorder=4,
           edgecolor="white", linewidth=0.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("template rank (1 = most frequent)"); ax.set_ylabel("lines (log scale)")
ax.set_title(f"{len(tv)} templates: top 10 cover {tv.head(10).sum()/len(df):.0%} of lines, "
             f"{(tv < 100).sum()} templates have <100 lines")
for tid, txt, off in [("E168", "generating core.N (36%)", (10, 2)), ("E15", "TLB error interrupt (alert)", (10, -16)),
                      ("E38", "CE sym N, at ADDR (correctable ECC)", (10, 10))]:
    r = list(tv.index).index(tid) + 1
    ax.annotate(txt, (r, tv[tid]), xytext=off, textcoords="offset points", fontsize=8, color=TXT2)
ax.legend(loc="lower left")
fig.savefig(f"{figd}/fig2_template_long_tail.png")
plt.close(fig)

# ---- Fig 3: alert lines vs incidents per category ----
cat = pd.read_csv(f"{out}/alert_categories.csv").set_index("category").head(15)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
y = np.arange(len(cat))[::-1]
h = 0.38
ax.barh(y + h / 2, cat["lines"], height=h - 0.04, color=BLUE, label="alert lines")
ax.barh(y - h / 2, cat["inc_30m"], height=h - 0.04, color=ORANGE, label="incidents (30-min grouping)")
ax.set_xscale("log")
ax.set_yticks(y); ax.set_yticklabels(cat.index)
for yi, (l, i) in zip(y, zip(cat["lines"], cat["inc_30m"])):
    ax.text(l * 1.15, yi + h / 2, f"{l:,}", va="center", fontsize=7.5, color=TXT2)
    ax.text(i * 1.15, yi - h / 2, f"{i}", va="center", fontsize=7.5, color=TXT2)
ax.set_xlabel("count (log scale)")
ax.set_title("348k alert lines collapse to ~1,000 incidents:\ncount incidents, not lines, when evaluating")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
fig.savefig(f"{figd}/fig3_alert_lines_vs_incidents.png")
plt.close(fig)

# ---- Fig 4: precursor example on one node (correctable DDR errors -> fatal TLB error) ----
node, t_end = "R47-M1-N4-C:J17-U11", pd.Timestamp("2005-12-03 07:57:10.801718")
h = df[(df.node == node) & (df.time >= t_end - pd.Timedelta(hours=26)) & (df.time <= t_end + pd.Timedelta(minutes=2))]
fams = [("CE sym N, at ADDR (correctable symbol)", ["E38"], BLUE),
        ("N ddr error(s) detected and corrected", ["E4", "E5", "E354", "E355"], AQUA),
        ("ddr: Suppressing further CE interrupts", ["E112"], VIOLET),
        ("non-alert FATAL crash dump", None, TXT2),
        ("ALERT (KERNTLBE: instruction TLB error)", "ALERT", ORANGE)]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
for k, (nm, ids, col) in enumerate(fams):
    if ids == "ALERT":
        s = h[h.is_alert]
    elif ids is None:
        s = h[(~h.is_alert) & (h.level == "FATAL")]
    else:
        s = h[h.template_id.isin(ids) & ~h.is_alert]
    a1.scatter(s.time, np.full(len(s), len(fams) - k), s=18 if ids != "ALERT" else 60,
               color=col, marker="|" if ids != "ALERT" else "v", linewidths=1.2)
a1.set_yticks(range(1, len(fams) + 1)); a1.set_yticklabels([f[0] for f in fams][::-1], fontsize=8)
a1.set_title(f"Precursor example: node {node} logs memory (ECC) corrections for ~22 h before a fatal error")
a1.grid(axis="y", visible=False)
tot = h[h.template_id.isin(["E354", "E355"])].copy()
tot["n"] = tot.content.str.extract(r"total of (\d+) ddr").astype(float)
a2.plot(tot.time, tot.n, marker="o", ms=4, lw=1.4, color=AQUA)
a2.set_yscale("log")
a2.set_ylabel("corrected DDR errors\nper report (log)")
a2.axvline(t_end, color=ORANGE, lw=1.4, ls="--")
a2.text(t_end, a2.get_ylim()[1], " fatal", color=TXT2, fontsize=8, va="top")
a2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
a2.set_xlabel("local time")
fig.savefig(f"{figd}/fig4_precursor_example_node.png")
plt.close(fig)

# ---- Fig 5: spatial map: single-node incidents and CE lines per midplane (8x8 racks x 2 midplanes) ----
loc = inc[(inc.nodes == 1) & inc.first_node.str.contains(":J", na=False)]
loc_mp = loc.first_node.str.slice(0, 6).value_counts()
ce_mp = df[df.template_id.isin(["E38", "E4", "E5", "E354", "E355"])].groupby("midplane", observed=True).size()
sw = inc[inc.midplanes >= 32]


def grid(series):
    g = np.zeros((8, 16))
    for r in range(8):
        for c in range(8):
            for m in range(2):
                g[r, c * 2 + m] = series.get(f"R{r}{c}-M{m}", 0)
    return g


fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
for ax, (g, ttl, lab) in zip(axs, [(grid(loc_mp), "Single-node incidents per midplane", "incidents"),
                                   (grid(ce_mp), "Correctable DDR-error lines per midplane", "lines (log10)")]):
    if lab.startswith("lines"):
        g = np.log10(g + 1)
    im = ax.imshow(g, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(0, 16, 2) + 0.5); ax.set_xticklabels([f"col {c}" for c in range(8)], fontsize=7)
    ax.set_yticks(range(8)); ax.set_yticklabels([f"row {r}" for r in range(8)], fontsize=7)
    ax.set_title(ttl, fontsize=10)
    ax.grid(False)
    for c in range(1, 8):
        ax.axvline(c * 2 - 0.5, color="white", lw=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(lab, fontsize=8)
    cb.outline.set_visible(False)
fig.suptitle("Where failures sit: rack R<row><col>, two midplanes (M0|M1) per rack. Local failures and memory "
             f"errors cluster on a few midplanes\n(+ {len(sw)} system-wide incidents hit >=32 midplanes at once - not shown)",
             fontsize=10.5, fontweight="bold", y=1.04)
fig.savefig(f"{figd}/fig5_spatial_midplane_map.png")
plt.close(fig)

# ---- Fig 6: early-warning value of signals vs recurrence ----
g = pd.read_csv(f"{out}/precursor_grid.csv")
g = g[g.window == "1h"].sort_values("P(alert|flag)")
base = pd.read_csv(f"{out}/precursor_grid.csv")
fig, ax = plt.subplots(figsize=(8.8, 5))
y = np.arange(len(g))
ax.scatter(g["P(alert|flag)"] * 100, y, s=40, color=BLUE, zorder=3)
br = (g["P(alert|no flag)"] * (1 - g.flag_rate) + g["P(alert|flag)"] * g.flag_rate).iloc[0] * 100
ax.axvline(br, color=TXT2, ls="--", lw=1.2)
ax.text(br, len(g) - 0.45, f" base rate {br:.1f}%", color=TXT2, fontsize=8)
for yi, (pv, rc, n) in enumerate(zip(g["P(alert|flag)"], g["recall"], g["anchors_flagged"])):
    ax.text(max(pv * 100, br) + 1.2, yi, f"recall {rc:.0%}, n={n:,}", va="center", fontsize=7.5, color=TXT2)
ax.set_yticks(y); ax.set_yticklabels(g.family, fontsize=8)
ax.set_xlabel("P(an alert starts within the next hour | signal seen in the last hour), %")
ax.set_xlim(0, 60)
ax.set_ylim(-0.6, len(g) - 0.2)
ax.set_title("System-wide early warning is weak: few signals beat the base rate,\n"
             "and the ones that do fire rarely (quiet 5-min anchors, 1h look-back)")
ax.grid(axis="y", visible=False)
fig.savefig(f"{figd}/fig6_precursor_signal_strength.png")
plt.close(fig)
print("figures written")
