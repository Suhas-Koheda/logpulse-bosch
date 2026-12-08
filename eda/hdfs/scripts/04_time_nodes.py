"""Temporal patterns of anomalies, precursor signals, and correlation keys (datanode IP, pid, job id).

Usage: python3 -P scripts/04_time_nodes.py <HDFS_v1.parquet> <block_table.parquet> <figdir> <outdir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pq_path, bt_path, figdir, outdir = sys.argv[1:5]
pd.set_option("display.width", 250)
bt = pd.read_parquet(bt_path).set_index("block_id")
bt["Type"] = bt["Type"].fillna(-1).astype(int)
EIDS = [f"E{i}" for i in range(1, 30)]

# ---------------------------------------------------------------- job id per block
e22 = pd.read_parquet(pq_path, columns=["block_id", "content"], filters=[("template_id", "==", "E22")])
path = e22["content"].str.extract(r"allocateBlock: (\S+)")[0]
e22["job"] = path.str.extract(r"(?:job|task)_(\d+_\d+)")[0]
e22["kind"] = np.select([path.str.contains("/mapred/system/"), path.str.contains("_logs/history"),
                         path.str.contains("_temporary/")], ["job-files(jar/xml/split)", "job-history", "task-output(part-*)"], "other")
bt = bt.join(e22.set_index("block_id")[["job", "kind"]])
print("== blocks by file kind (from allocateBlock path)\n", pd.crosstab(bt.kind, bt.Label, margins=True).to_string())
jobs = bt.groupby("job").agg(blocks=("y", "size"), anomalies=("y", "sum"), start=("t_start", "min"), end=("t_start", "max"))
jobs["rate"] = (jobs.anomalies / jobs.blocks).round(4)
print("\n== per job (block counts, anomaly rate, first/last block allocation)\n", jobs.sort_values("start").to_string())
jobs.to_csv(os.path.join(outdir, "jobs.csv"))

# ---------------------------------------------------------------- temporal clustering of anomalies
bt["min"] = bt.t_start.dt.floor("min")
tmin = pd.date_range(bt["min"].min(), bt["min"].max(), freq="min")
nb = bt.groupby("min").size().reindex(tmin, fill_value=0)
na = bt.groupby("min")["y"].sum().reindex(tmin, fill_value=0)
p = bt.y.mean()
exp_var = (nb * p * (1 - p)).sum()
obs_var = ((na - nb * p) ** 2).sum()
print(f"\n== temporal clustering: anomaly onsets per minute; overdispersion (observed/expected-binomial variance) = {obs_var / exp_var:.1f}")
print(f"minutes with >=1 block start: {(nb > 0).sum():,}; with >=1 anomaly onset: {(na > 0).sum():,}")
srt = na.sort_values(ascending=False)
for k in [10, 60, 120]:
    print(f"share of anomalies whose block started in the top {k} minutes: {100 * srt.head(k).sum() / na.sum():.1f}% (those minutes hold {100 * nb[srt.head(k).index].sum() / nb.sum():.1f}% of blocks)")
rate10 = (bt.set_index("t_start").resample("10min")["y"].agg(["size", "sum"]))
rate10["rate"] = rate10["sum"] / rate10["size"].replace(0, np.nan)
print("10-min bins: anomaly rate describe\n", rate10["rate"].describe(percentiles=[.1, .5, .9, .99]).round(4).to_string())
print("top 10 ten-minute bins by anomaly count:\n", rate10.sort_values("sum", ascending=False).head(10).to_string())
# per type timeline summary
big_types = bt[bt.y == 1].Type.value_counts().head(7).index.tolist()
for t in big_types:
    s = bt[(bt.y == 1) & (bt.Type == t)].t_start
    h = s.dt.floor("h").value_counts()
    print(f"type {t:>2}: n={len(s):>5,} first={s.min()} last={s.max()}  busiest hour={h.idxmax()} ({h.max()} = {100 * h.max() / len(s):.0f}%)  hours with any: {h.size}")

# ---------------------------------------------------------------- precursor analysis (per-minute series)
lines = pd.read_parquet(pq_path, columns=["timestamp", "level", "template_id", "block_id"])
lines["min"] = lines.timestamp.dt.floor("min")
lines["blk_anom"] = lines.block_id.map(bt.y).astype("int8")
tl = pd.date_range(lines["min"].min(), lines["min"].max(), freq="min")
vol = lines.groupby("min").size().reindex(tl, fill_value=0)
warn = lines[lines.level == "WARN"].groupby("min").size().reindex(tl, fill_value=0)
warn_norm = lines[(lines.level == "WARN") & (lines.blk_anom == 0)].groupby("min").size().reindex(tl, fill_value=0)
anom_lines = lines[lines.blk_anom == 1].groupby("min").size().reindex(tl, fill_value=0)
ons = na.reindex(tl, fill_value=0)
nbs = nb.reindex(tl, fill_value=0)
vol_tpl_burst = lines[lines["min"].isin(vol[vol > 13358].index)].template_id.value_counts(normalize=True).head(5)
print("\n== template mix in burst minutes (>13,358 lines/min):\n", vol_tpl_burst.round(3).to_string())
print("anomaly onsets in burst minutes:", int(ons[vol > 13358].sum()), "of", int(ons.sum()),
      f"; anomaly rate of blocks started in burst minutes: {ons[vol > 13358].sum() / max(nbs[vol > 13358].sum(), 1):.4f} vs overall {p:.4f}")
# event touch: share of each minute's lines that belong to anomalous blocks
print(f"minutes where >50% of lines belong to anomalous blocks: {(anom_lines / vol.replace(0, np.nan) > 0.5).sum()}")

def xcorr(x, y, lags):
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    return pd.Series({L: (x.shift(L) * y).mean() for L in lags})  # L>0: x leads y by L minutes

lags = range(-60, 61, 1)
xc_warn = xcorr(warn_norm.astype(float), ons.astype(float), lags)
xc_vol = xcorr(vol.astype(float), ons.astype(float), lags)
print("\n== cross-correlation with anomaly onsets/min (lag>0 = signal LEADS anomalies)")
for name, xc in [("WARN lines from NORMAL blocks", xc_warn), ("total volume", xc_vol)]:
    print(f"{name}: lag0={xc[0]:.3f}  max={xc.max():.3f} at lag {xc.idxmax()}  | lag+5={xc[5]:.3f} lag+15={xc[15]:.3f} lag+30={xc[30]:.3f} lag-15={xc[-15]:.3f}")
# event study: anomaly episodes = minutes with onsets >= 99th pct of minutes having onsets, first minute of each run
thr = ons[ons > 0].quantile(0.95)
ep = ons[ons >= thr]
ep_start = ep.index[np.r_[True, np.diff(ep.index.values).astype("timedelta64[m]").astype(int) > 30]]
print(f"\nanomaly episodes (onsets/min >= {thr:.0f}, separated by >30 min): {len(ep_start)}")
rows = []
for t0 in ep_start:
    pre = slice(t0 - pd.Timedelta(minutes=30), t0 - pd.Timedelta(minutes=1))
    base = slice(t0 - pd.Timedelta(minutes=180), t0 - pd.Timedelta(minutes=31))
    rows.append(dict(t0=t0, onsets_at_t0=int(ons[t0]),
                     anom_pre30=int(ons[pre].sum()), warn_norm_pre30_per_min=warn_norm[pre].mean(),
                     warn_norm_base_per_min=warn_norm[base].mean(), vol_pre30_per_min=vol[pre].mean(), vol_base_per_min=vol[base].mean(),
                     types=",".join(map(str, bt[(bt.y == 1) & (bt["min"] == t0)].Type.value_counts().head(2).index))))
epd = pd.DataFrame(rows)
print(epd.to_string(float_format=lambda v: f"{v:.1f}"))
epd.to_csv(os.path.join(outdir, "anomaly_episodes.csv"), index=False)

# within-block lead time: how long after the block starts does the first anomaly-only event appear?
anom_only = ["E1", "E7", "E8", "E10", "E12", "E13", "E14", "E15", "E17", "E19", "E20", "E24", "E27", "E28", "E29"]
be_a = lines[(lines.blk_anom == 1)][["timestamp", "template_id", "block_id"]].copy()
be_a["template_id"] = be_a.template_id.astype(str)
first_bad = be_a[be_a.template_id.isin(anom_only)].groupby("block_id").timestamp.min()
ab = bt[bt.y == 1].copy()
ab["first_bad"] = first_bad
ab["lead_s"] = (ab.first_bad - ab.t_start).dt.total_seconds()
print(f"\n== within-block timing (anomalous blocks). blocks containing an anomaly-only template: {ab.first_bad.notna().sum():,} / {len(ab):,}")
print("seconds from block allocation to first anomaly-only event:\n", ab.lead_s.describe(percentiles=[.25, .5, .75, .9]).round(0).to_string())
print("by type (median s):", ab.groupby("Type").lead_s.median().dropna().round(0).to_dict())
del be_a

# ---------------------------------------------------------------- correlation keys: datanode IPs and pids
ipl = pd.read_parquet(pq_path, columns=["line_id", "pid", "template_id", "block_id", "content", "timestamp"],
                      filters=[("template_id", "in", ["E5", "E26", "E4", "E3", "E7", "E13", "E20", "E21"])])
ipl["template_id"] = ipl.template_id.astype(str)
e5 = ipl[ipl.template_id == "E5"].copy()
e5[["src", "dest"]] = e5.content.str.extract(r"src: /([\d.]+):\d+ dest: /([\d.]+):\d+")
print(f"\n== datanodes: distinct E5 'dest' IPs (nodes that received blocks): {e5.dest.nunique()}; distinct src IPs: {e5.src.nunique()}")
print(f"E5 lines where src IP == dest IP (client writing from the same machine = 1st pipeline hop): {(e5.src == e5.dest).mean():.3f}")
# pid as link: E7 (writeBlock exception, no IP in text) -> E5 with same block & pid gives the node
e7 = ipl[ipl.template_id == "E7"][["block_id", "pid", "line_id"]]
link = e7.merge(e5[["block_id", "pid", "dest"]], on=["block_id", "pid"], how="left")
print(f"E7 lines that can be attributed to a node via (block_id, pid) -> E5 dest: {link.dest.notna().mean():.3f}")
pid_nodes = e5.groupby("pid").dest.nunique()
print(f"pids seen on >1 datanode (pid is NOT globally unique): {(pid_nodes > 1).sum():,} of {len(pid_nodes):,}")
# per-node block participation and anomaly rate
nodes = e5[["block_id", "dest"]].drop_duplicates()
nodes["y"] = nodes.block_id.map(bt.y)
nodes["Type"] = nodes.block_id.map(bt.Type)
per_node = nodes.groupby("dest").agg(blocks=("y", "size"), anom=("y", "sum"))
per_node["rate"] = per_node.anom / per_node.blocks
print("per-node anomaly rate (blocks the node received):\n", per_node.rate.describe(percentiles=[.05, .5, .95]).round(4).to_string())
# first-hop node of each anomalous block (earliest E5 line) -> concentration by type
first = e5.sort_values("line_id").drop_duplicates("block_id")[["block_id", "dest"]].set_index("block_id").dest
bt["first_node"] = first
an = bt[bt.y == 1]
print("anomalous blocks: top first-hop nodes:", an.first_node.value_counts().head(5).to_dict())
print(f"share of anomalies on top-1 / top-5 first-hop node: {an.first_node.value_counts(normalize=True).head(1).sum():.3f} / {an.first_node.value_counts(normalize=True).head(5).sum():.3f}  "
      f"(uniform over {bt.first_node.nunique()} nodes would be {1 / bt.first_node.nunique():.3f} / {5 / bt.first_node.nunique():.3f})")
gini = lambda v: (np.abs(np.subtract.outer(v, v)).mean() / (2 * v.mean())) if len(v) else np.nan
cnt_all = bt.first_node.value_counts(); cnt_an = an.first_node.value_counts().reindex(cnt_all.index, fill_value=0)
print(f"Gini of first-hop node counts: all blocks {gini(cnt_all.values.astype(float)):.3f}, anomalous blocks {gini(cnt_an.values.astype(float)):.3f}")
for t in big_types:
    vc = an[an.Type == t].first_node.value_counts(normalize=True)
    print(f"  type {t:>2}: top node share {vc.iloc[0]:.3f} ({vc.index[0]}), nodes involved {vc.size}")
# per node anomaly rate standardised (z) -> any outlier node?
per_node["z"] = (per_node.anom - per_node.blocks * p) / np.sqrt(per_node.blocks * p * (1 - p))
print("nodes with highest anomaly z-score:\n", per_node.sort_values("z", ascending=False).head(6).round(3).to_string())
# WARN E4 by serving node
e4 = ipl[ipl.template_id == "E4"].content.str.extract(r"^([\d.]+):\d+")[0]
e3 = ipl[ipl.template_id == "E3"].content.str.extract(r"^([\d.]+):\d+")[0]
srv = pd.DataFrame({"served_ok": e3.value_counts(), "served_exc": e4.value_counts()}).fillna(0)
srv["exc_share"] = srv.served_exc / (srv.served_exc + srv.served_ok)
print("E4 'Got exception while serving' share per serving node:\n", srv.exc_share.describe(percentiles=[.05, .5, .95]).round(3).to_string())
# node x time: in top anomaly episodes, share of anomalous blocks on top node
for t0 in ep_start[:12]:
    w = an[(an.t_start >= t0) & (an.t_start < t0 + pd.Timedelta(minutes=10))]
    vc = w.first_node.value_counts(normalize=True)
    print(f"  episode {t0}: {len(w)} anomalous blocks in 10 min, top node share {vc.iloc[0] if len(vc) else np.nan:.2f}, distinct nodes {vc.size}")

# ---------------------------------------------------------------- write-latency proxy
# seconds from block allocation (E22) to last 'blockMap updated' (E26) = how long the 3-replica write took
e26_last = ipl[ipl.template_id == "E26"].groupby("block_id").timestamp.max()
bt["write_s"] = (e26_last - bt.t_start).dt.total_seconds()
print("\n== write-latency proxy (E22 allocate -> last E26 blockMap updated), seconds, 1-s resolution")
print(bt.groupby("Label").write_s.describe(percentiles=[.5, .9, .99]).round(1).to_string())
wl = bt.set_index("t_start").write_s.resample("10min").median()
print("10-min median write latency over time: describe\n", wl.describe().round(2).to_string())
bt[["job", "kind", "first_node", "write_s"]].to_parquet(os.path.join(outdir, "block_extra.parquet"))

# ---------------------------------------------------------------- FIGURE 3: anomaly timeline
TYPE_COL = {5: "#1f77b4", 31: "#d62728", 3: "#ff7f0e", 0: "#2ca02c", 4: "#9467bd", 1: "#8c564b", 21: "#e377c2"}
an10 = bt[bt.y == 1].assign(T=lambda d: np.where(d.Type.isin(TYPE_COL), d.Type, -1)).set_index("t_start").groupby("T").resample("10min").size().unstack(0).fillna(0)
fig, ax = plt.subplots(4, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.6, 1, 1]})
ax[0].plot(rate10.index, rate10["size"], color="#555", lw=0.8)
ax[0].set_ylabel("blocks / 10 min")
ax[0].set_title("New blocks written per 10 min (by block start time) - the workload")
bottom = np.zeros(len(an10))
for T in [t for t in TYPE_COL if t in an10.columns] + ([-1] if -1 in an10.columns else []):
    ax[1].bar(an10.index, an10[T].values, width=0.0069, bottom=bottom, color=TYPE_COL.get(T, "#999"), label=f"type {T}" if T != -1 else "other types", align="edge")
    bottom += an10[T].values
ax[1].set_ylabel("anomalous blocks / 10 min")
ax[1].set_title("Anomalous blocks per 10 min, coloured by loghub anomaly type code - anomalies come in type-specific episodes")
ax[1].legend(ncol=8, fontsize=7, loc="upper left")
ax[2].plot(rate10.index, 100 * rate10["rate"], color="#c0392b", lw=0.8)
ax[2].axhline(100 * p, color="k", ls=":", lw=0.8, label=f"overall {100 * p:.1f}%")
ax[2].set_ylabel("% anomalous")
ax[2].set_title("Anomaly rate among blocks started in each 10-min bin")
ax[2].legend(fontsize=8)
wn10 = warn_norm.resample("10min").sum(); an_l10 = lines[(lines.level == "WARN") & (lines.blk_anom == 1)].set_index("timestamp").resample("10min").size()
ax[3].plot(wn10.index, wn10.values, color="#d68910", lw=0.8, label="WARN lines from NORMAL blocks")
ax[3].plot(an_l10.index, an_l10.values, color="#7d3c98", lw=0.8, label="WARN lines from ANOMALOUS blocks")
ax[3].set_ylabel("WARN lines / 10 min")
ax[3].set_title("WARN volume is dominated by normal blocks (benign 'Got exception while serving')")
ax[3].legend(fontsize=8)
ax[3].set_xlabel("time")
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig3_anomaly_timeline.png"), dpi=130)
print("saved fig3")

# ---------------------------------------------------------------- FIGURE 5: nodes
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].scatter(per_node.blocks, 100 * per_node.rate, s=12, color="#3b6ea8")
ax[0].axhline(100 * p, color="k", ls=":", lw=0.8, label="overall anomaly rate")
for ip, r in per_node.sort_values("z", ascending=False).head(3).iterrows():
    ax[0].annotate(ip, (r.blocks, 100 * r.rate), fontsize=7)
ax[0].set_xlabel("blocks received by datanode (E5 'dest')")
ax[0].set_ylabel("% of those blocks labelled anomalous")
ax[0].set_title(f"Per-datanode anomaly rate ({len(per_node)} datanodes)")
ax[0].legend(fontsize=8)
ax[1].plot(xc_warn.index, xc_warn.values, label="WARN lines from normal blocks", color="#d68910")
ax[1].plot(xc_vol.index, xc_vol.values, label="total log volume", color="#3b6ea8")
ax[1].axvline(0, color="k", lw=0.6)
ax[1].set_xlabel("lag in minutes (positive = signal precedes anomaly onsets)")
ax[1].set_ylabel("Pearson correlation")
ax[1].set_title("Cross-correlation of per-minute signals with anomaly onsets")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig5_nodes_and_precursors.png"), dpi=130)
print("saved fig5")

# ---------------------------------------------------------------- normal spikes vs anomalous events
burst_min = vol[vol > 13358].index
lines["tid"] = lines.template_id.astype(str)
in_burst = lines["min"].isin(burst_min)
print(f"\n== burst minutes: {len(burst_min)} minutes hold {100 * in_burst.mean():.1f}% of all lines")
print(f"share of lines from anomalous blocks: in burst minutes {100 * lines.loc[in_burst, 'blk_anom'].mean():.2f}% vs outside {100 * lines.loc[~in_burst, 'blk_anom'].mean():.2f}%")
ao = lines.tid.isin(anom_only)
print(f"anomaly-only events (E20, E28, E7, ...): {ao.sum():,}; of which in burst minutes: {100 * (ao & in_burst).sum() / ao.sum():.1f}%")
print("anomaly-only events in burst minutes by template:", lines.loc[ao & in_burst, "tid"].value_counts().head(5).to_dict())
