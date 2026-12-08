"""Per-datanode 'confirmation latency' (a response-time proxy) and robustness of the per-node findings.

confirmation lag of a replica = time of the NameNode's 'blockMap updated: <node> is added to <blk>' (E26)
minus the block's allocation time (E22). Normal: tens of seconds. A node that is slow/unhealthy confirms late.

Usage: python3 -P scripts/04c_confirm_latency.py <HDFS_v1.parquet> <block_table.parquet> <outdir>
"""
import os
import sys

import numpy as np
import pandas as pd

pq_path, bt_path, outdir = sys.argv[1:4]
pd.set_option("display.width", 250)
bt = pd.read_parquet(bt_path).set_index("block_id")
bt["Type"] = bt["Type"].fillna(-1).astype(int)
p = bt.y.mean()
ipl = pd.read_parquet(pq_path, columns=["timestamp", "template_id", "block_id", "content"],
                      filters=[("template_id", "in", ["E5", "E26"])])
ipl["template_id"] = ipl.template_id.astype(str)
e5 = ipl[ipl.template_id == "E5"]
e26 = ipl[ipl.template_id == "E26"]
r5 = pd.DataFrame({"block_id": e5.block_id.values, "node": e5.content.str.extract(r"dest: /([\d.]+):")[0].values}).drop_duplicates()
r26 = pd.DataFrame({"block_id": e26.block_id.values, "node": e26.content.str.extract(r"updated: ([\d.]+):")[0].values,
                    "t": e26.timestamp.values})
# how well does the E5 'dest' IP agree with the NameNode's replica list?
s5 = r5.groupby("block_id").node.apply(frozenset)
s26 = r26.groupby("block_id").node.apply(frozenset)
both = pd.DataFrame({"s5": s5, "s26": s26}).dropna()
both["y"] = both.index.map(bt.y)
nb = both[both.y == 0]
print(f"normal blocks: E5-dest set == E26 set: {(nb.s5 == nb.s26).mean():.3f};  E5-dest set is a subset of E26 set: {np.mean([a <= b for a, b in zip(nb.s5, nb.s26)]):.3f}")
print(f"normal blocks: mean distinct E5-dest IPs {nb.s5.apply(len).mean():.2f} vs distinct E26 nodes {nb.s26.apply(len).mean():.2f}")

# robustness: per-node anomaly rate with three definitions of 'node involved in block'
union = pd.concat([r5, r26[["block_id", "node"]]]).drop_duplicates()
for name, df in [("E5 dest", r5), ("E26 (NameNode replica list)", r26[["block_id", "node"]].drop_duplicates()), ("union", union)]:
    d = df.assign(y=df.block_id.map(bt.y)).groupby("node").agg(blocks=("y", "size"), anom=("y", "sum"))
    d["rate"] = d.anom / d.blocks
    d["z"] = (d.anom - d.blocks * p) / np.sqrt(d.blocks * p * (1 - p))
    top = d.sort_values("z", ascending=False).head(5)
    print(f"\n[{name}] nodes={len(d)} median rate={d.rate.median():.4f}; top-5 by z: " +
          "; ".join(f"{i} rate={r.rate:.3f} z={r.z:.0f}" for i, r in top.iterrows()))

# confirmation lag
first26 = r26.groupby(["block_id", "node"]).t.min().reset_index()
first26["lag_s"] = (first26.t - first26.block_id.map(bt.t_start)).dt.total_seconds()
first26["y"] = first26.block_id.map(bt.y)
print("\nconfirmation lag (s) by label:\n", first26.groupby("y").lag_s.describe(percentiles=[.5, .9, .99]).round(1).to_string())
SLOW = 120
first26["slow"] = first26.lag_s > SLOW
first26["bin"] = first26.block_id.map(bt.t_start).dt.floor("10min")
g = first26.groupby(["node", "bin"]).agg(n=("slow", "size"), slow=("slow", "mean"), anom=("y", "mean")).reset_index()
g = g[g.n >= 10]
cl = g.groupby("bin").slow.median().rename("cluster_slow")
g = g.merge(cl, on="bin")
for n in ["10.251.106.10", "10.251.39.160", "10.251.123.33", "10.251.107.50"]:
    s = g[g.node == n].set_index("bin").sort_index()
    peak = s.anom.idxmax()
    w = s.loc[peak - pd.Timedelta(hours=2): peak + pd.Timedelta(minutes=30)]
    print(f"\nnode {n}: peak 10-min bin {peak} (anomaly share of its replicas {s.anom.max():.2f}). Window -2h..+30min:")
    print(w[["n", "slow", "cluster_slow", "anom"]].round(2).T.to_string())
# pooled lead test: does a node's slow-confirm share in bin t-1 predict its anomaly share in bin t?
g = g.sort_values(["node", "bin"])
g["anom_next"] = g.groupby("node").anom.shift(-1)
g["slow_prev"] = g.groupby("node").slow.shift(1)
g["anom_prev"] = g.groupby("node").anom.shift(1)
v = g.dropna(subset=["anom_next"])
print(f"\npooled over node x 10-min bins (n={len(v):,}): spearman(slow_t, anom_t+1) = {v.slow.corr(v.anom_next, method='spearman'):.3f}; "
      f"spearman(anom_t, anom_t+1) = {v.anom.corr(v.anom_next, method='spearman'):.3f}; spearman(slow_t, anom_t) = {v.slow.corr(v.anom, method='spearman'):.3f}")
hi = v[v.slow > 0.5]
print(f"node-bins with >50% slow confirmations: {len(hi):,}; their next-bin anomaly share median {hi.anom_next.median():.3f} vs all bins {v.anom_next.median():.3f}")
g.to_csv(os.path.join(outdir, "node_10min_confirm_latency.csv"), index=False)
