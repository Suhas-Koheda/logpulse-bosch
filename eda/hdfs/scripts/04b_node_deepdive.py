"""Deep dive: are anomalies explained by a few misbehaving datanodes? + rate-normalised precursor check.

Usage: python3 -P scripts/04b_node_deepdive.py <HDFS_v1.parquet> <block_table.parquet> <block_extra.parquet> <figdir> <outdir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pq_path, bt_path, bx_path, figdir, outdir = sys.argv[1:6]
pd.set_option("display.width", 250)
bt = pd.read_parquet(bt_path).set_index("block_id").join(pd.read_parquet(bx_path))
bt["Type"] = bt["Type"].fillna(-1).astype(int)
p = bt.y.mean()

ipl = pd.read_parquet(pq_path, columns=["line_id", "timestamp", "template_id", "block_id", "content"],
                      filters=[("template_id", "in", ["E5", "E26", "E18", "E25", "E28", "E27", "E23"])])
ipl["template_id"] = ipl.template_id.astype(str)
e5 = ipl[ipl.template_id == "E5"].copy()
e5["node"] = e5.content.str.extract(r"dest: /([\d.]+):")[0]
e26 = ipl[ipl.template_id == "E26"].copy()
e26["node"] = e26.content.str.extract(r"updated: ([\d.]+):")[0]

# 1. missing confirmations: node received the block (E5) but NameNode never recorded it (no E26 for that node)
recv = e5[["block_id", "node"]].drop_duplicates()
conf = e26[["block_id", "node"]].drop_duplicates().assign(confirmed=1)
mc = recv.merge(conf, on=["block_id", "node"], how="left")
mc["confirmed"] = mc.confirmed.fillna(0).astype(int)
mc["y"] = mc.block_id.map(bt.y)
mc["Type"] = mc.block_id.map(bt.Type)
unconf = mc[mc.confirmed == 0]
print(f"(block,node) receive events: {len(mc):,}; never confirmed by NameNode: {len(unconf):,}; of which in anomalous blocks: {unconf.y.mean():.3f}")
vc = unconf[unconf.y == 1].node.value_counts()
print(f"unconfirmed replicas in anomalous blocks: {vc.sum():,}; top nodes: {vc.head(6).to_dict()}")
print(f"  share on top-2 nodes: {vc.head(2).sum() / vc.sum():.3f}")
print("  by type, top unconfirmed node share:")
for t, g in unconf[unconf.y == 1].groupby("Type"):
    if len(g) >= 100:
        v = g.node.value_counts(normalize=True)
        print(f"    type {t:>2}: n={len(g):>5,} top={v.index[0]} {v.iloc[0]:.3f}  2nd={v.index[1]} {v.iloc[1]:.3f}")

# 2. per-node activity over time for suspicious nodes
per_node = recv.assign(y=recv.block_id.map(bt.y)).groupby("node").agg(blocks=("y", "size"), anom=("y", "sum"))
per_node["rate"] = per_node.anom / per_node.blocks
per_node["z"] = (per_node.anom - per_node.blocks * p) / np.sqrt(per_node.blocks * p * (1 - p))
sus = per_node.sort_values("z", ascending=False).head(4).index.tolist()
small = per_node.sort_values("blocks").head(3)
print("\nnodes with fewest received blocks:\n", small.round(3).to_string())
sus_all = sus  # top-4 excess-anomaly nodes (the low-volume node 10.250.19.102 is the job-submitting client, not plotted)
e5f = e5.drop_duplicates(["block_id", "node"]).copy()
e5f["h"] = e5f.timestamp.dt.floor("h")
e5f["y"] = e5f.block_id.map(bt.y)
hours = pd.date_range(e5f.h.min(), e5f.h.max(), freq="h")
med_node = e5f.groupby(["h", "node"]).size().unstack(fill_value=0).reindex(hours, fill_value=0).median(axis=1)
act = {}
for n in sus_all:
    s = e5f[e5f.node == n]
    act[n] = pd.DataFrame({"recv": s.groupby("h").size(), "anom": s.groupby("h").y.sum()}).reindex(hours, fill_value=0)
    a = act[n]
    zero_hours = a.index[(a.recv == 0) & (med_node > 50)]
    print(f"\nnode {n}: blocks={per_node.loc[n, 'blocks']:,} anom={per_node.loc[n, 'anom']:,} rate={per_node.loc[n, 'rate']:.3f}")
    print(f"   busy hours (median node>50 blocks) where this node received 0 blocks: {len(zero_hours)} -> {[str(h) for h in zero_hours[:12]]}")
    tt = bt.loc[s[s.y == 1].block_id.unique()].Type.value_counts().head(4).to_dict()
    print(f"   anomaly types among its anomalous blocks: {tt}")
    top_h = a.anom.sort_values(ascending=False).head(4)
    print(f"   hours with most anomalies: {[(str(h), int(v), int(a.recv[h])) for h, v in top_h.items()]}")
# 3. replication-source / target for type 0 (re-replication) anomalies
e18 = ipl[ipl.template_id == "E25"].copy()
e18["src"] = e18.content.str.extract(r"ask ([\d.]+):")[0]
e18["y"] = e18.block_id.map(bt.y)
print("\nE25 'ask X to replicate' (NameNode orders a new copy) - lines:", len(e18), " in anomalous blocks:", int(e18.y.sum()))
print("   time distribution of E25 by hour (top):", e18.timestamp.dt.floor("h").value_counts().head(5).to_dict())

# 4. rate-normalised precursor check on 10-min bins with real write activity
lines = pd.read_parquet(pq_path, columns=["timestamp", "level", "block_id"])
lines["blk_anom"] = lines.block_id.map(bt.y).astype("int8")
b10 = bt.set_index("t_start").resample("10min").agg(blocks=("y", "size"), anom=("y", "sum"))
b10["rate"] = b10.anom / b10.blocks.replace(0, np.nan)
nb_write = bt[bt.y == 0].set_index("t_start").write_s.resample("10min").quantile(0.9)
b10["normal_write_p90"] = nb_write
b10["warn_norm"] = lines[(lines.level == "WARN") & (lines.blk_anom == 0)].set_index("timestamp").resample("10min").size().reindex(b10.index, fill_value=0)
b10["volume"] = lines.set_index("timestamp").resample("10min").size().reindex(b10.index, fill_value=0)
act_bins = b10[b10.blocks >= 1000]
print(f"\n== rate-normalised precursor check on {len(act_bins)} active 10-min bins (>=1000 new blocks)")
for col in ["warn_norm", "volume", "normal_write_p90"]:
    out = []
    for L in [0, 1, 2, 3, 6]:
        x = b10[col].shift(L).loc[act_bins.index]
        out.append(f"lag{L * 10}min r={x.corr(act_bins.rate, method='spearman'):+.3f}")
    print(f"  {col:>18}: " + "  ".join(out))
print("  autocorrelation of anomaly rate itself (lag 10 min):", round(act_bins.rate.autocorr(1), 3))
print("  normal-block write latency p90 per 10-min bin describe:\n", b10.normal_write_p90.describe().round(1).to_string())

# 5. type co-occurrence across 10-min bins
an = bt[bt.y == 1]
tp = an.set_index("t_start").groupby("Type").resample("10min").size().unstack(0).fillna(0)
big = an.Type.value_counts().head(6).index
print("\n== Spearman correlation of per-10-min counts between anomaly types\n", tp[big].corr(method="spearman").round(2).to_string())

# FIGURE 6: suspicious node activity
fig, axs = plt.subplots(len(sus_all), 1, figsize=(13, 2.0 * len(sus_all)), sharex=True)
for ax, n in zip(axs, sus_all):
    a = act[n]
    ax.bar(a.index, a.recv, width=0.035, color="#9fb7d4", label="blocks received by this node", align="edge")
    ax.plot(med_node.index, med_node.values, color="k", lw=0.8, ls=":", label="median node")
    ax.bar(a.index, a.anom, width=0.035, color="#c0392b", label="of which anomalous", align="edge")
    ax.set_ylabel("blocks / h", fontsize=8)
    ax.set_title(f"datanode {n}: {per_node.loc[n, 'blocks']:,} blocks, {100 * per_node.loc[n, 'rate']:.1f}% anomalous (cluster avg {100 * p:.1f}%)", fontsize=9)
axs[0].legend(fontsize=7, ncol=3, loc="upper right")
axs[-1].set_xlabel("time (hour bins)")
fig.suptitle("Datanodes with the most excess anomalies: hourly blocks received vs. anomalous", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig6_suspicious_datanodes.png"), dpi=130)
print("saved fig6")

# 6. per-hour: does one node explain most anomalies of that hour? (root-cause-in-one-node check)
rn = recv.assign(y=recv.block_id.map(bt.y), Type=recv.block_id.map(bt.Type),
                 h=recv.block_id.map(bt.t_start).dt.floor("h"))
rows = []
for h, g in rn.groupby("h"):
    an_blocks = g[g.y == 1].block_id.nunique()
    if an_blocks < 50:
        continue
    vc = g[g.y == 1].groupby("node").block_id.nunique().sort_values(ascending=False)
    top = vc.index[0]
    tn = g[g.node == top]
    rows.append(dict(hour=h, anomalous_blocks=an_blocks, top_node=top, share_touching_top=round(vc.iloc[0] / an_blocks, 3),
                     top_node_rate_that_hour=round(tn.y.mean(), 3), median_node_rate=round(g.groupby("node").y.mean().median(), 3),
                     main_type=int(g[(g.y == 1) & (g.node == top)].Type.mode().iloc[0])))
hr = pd.DataFrame(rows)
print("\n== per hour: node touching the most anomalous blocks (expected share if random ~ 3 replicas/203 nodes = 0.015)\n", hr.to_string())
hr.to_csv(os.path.join(outdir, "hourly_top_node.csv"), index=False)
t0 = bt[(bt.y == 1) & (bt.Type == 0)].index
inv = rn[rn.block_id.isin(t0)].groupby("block_id").node.apply(set)
for n in ["10.251.39.160", "10.251.123.33", "10.251.107.50", "10.251.106.10"]:
    print(f"type-0 anomalies whose pipeline includes {n}: {inv.apply(lambda s: n in s).mean():.3f}")
print(f"type-0 anomalies including at least one of those 4 nodes: {inv.apply(lambda s: bool(s & {'10.251.39.160', '10.251.123.33', '10.251.107.50', '10.251.106.10'})).mean():.3f}")
t4 = bt[(bt.y == 1) & (bt.Type == 4)].index
inv4 = rn[rn.block_id.isin(t4)].groupby("block_id").node.apply(set)
print(f"type-4 anomalies whose pipeline includes 10.251.106.10: {inv4.apply(lambda s: '10.251.106.10' in s).mean():.3f}")
e28 = ipl[ipl.template_id == "E28"].content.str.extract(r"on ([\d.]+):")[0].value_counts()
print("E28 'addStoredBlock request ... does not belong to any file' reporting node:", e28.head(4).to_dict(), "total", e28.sum())
e27 = ipl[ipl.template_id == "E27"].content.str.extract(r"on ([\d.]+):")[0].value_counts()
print("E27 'Redundant addStoredBlock request' reporting node:", e27.head(4).to_dict(), "total", e27.sum())
