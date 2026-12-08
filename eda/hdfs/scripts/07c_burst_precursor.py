"""Do deletion storms (volume bursts) precede anomaly episodes? Event study around each burst.

Usage: python3 -P scripts/07c_burst_precursor.py <HDFS_v1.parquet> <HDFS_v1_blocks.parquet> <outdir>
"""
import os
import sys

import numpy as np
import pandas as pd

pq, blocks_pq, outdir = sys.argv[1:4]
pd.set_option("display.width", 250)
bt = pd.read_parquet(blocks_pq).set_index("block_id")
bt["Type"] = bt.Type.fillna(-1).astype(int)
ts = pd.read_parquet(pq, columns=["timestamp"]).timestamp
vol = ts.dt.floor("min").value_counts().sort_index()
MINS = pd.date_range(vol.index.min(), vol.index.max(), freq="min")
vol = vol.reindex(MINS, fill_value=0)
THR = 13358  # median + 5*1.4826*MAD from 02_overview
bm = pd.Series(vol[vol > THR].index)
ev = bm[np.r_[True, (bm.diff() > pd.Timedelta(minutes=5)).values[1:]]].tolist()
e26 = pd.read_parquet(pq, columns=["timestamp", "block_id", "content"], filters=[("template_id", "==", "E26")])
e26["node"] = e26.content.str.extract(r"updated: ([\d.]+):")[0]
f26 = e26.groupby(["block_id", "node"]).timestamp.min().reset_index()
f26["lag"] = (f26.timestamp - f26.block_id.map(bt.t_start)).dt.total_seconds()
c120 = f26[f26.lag <= 120].groupby("block_id").size().reindex(bt.index, fill_value=0)
bt["late"] = (3 - c120.clip(upper=3)) / 3
P = bt.y.mean()
rows = []
for s in ev:
    pre = bt[(bt.t_start >= s - pd.Timedelta(minutes=30)) & (bt.t_start < s)]
    post = bt[(bt.t_start >= s) & (bt.t_start < s + pd.Timedelta(minutes=15))]
    late_ = bt[(bt.t_start >= s + pd.Timedelta(minutes=15)) & (bt.t_start < s + pd.Timedelta(minutes=60))]
    job = post.job.mode().iloc[0] if len(post) else None
    jr = bt[bt.job == job].y.mean() if job else np.nan
    rows.append(dict(burst_start=s, burst_lines=int(vol.loc[s: s + pd.Timedelta(minutes=5)].sum()),
                     pre30_blocks=len(pre), pre30_rate=pre.y.mean() if len(pre) else np.nan,
                     post15_blocks=len(post), post15_rate=post.y.mean() if len(post) else np.nan,
                     post15_late=post.late.mean() if len(post) else np.nan, post15_type0=int(((post.y == 1) & (post.Type == 0)).sum()),
                     post15_60_rate=late_.y.mean() if len(late_) else np.nan, job_writing=job, job_rate=jr))
R = pd.DataFrame(rows)
print(f"burst events (minutes > {THR} lines, merged within 5 min): {len(R)}")
print(R.to_string(float_format=lambda v: f"{v:.3f}"))
R.to_csv(os.path.join(outdir, "q2_burst_event_study.csv"), index=False)
w = R[R.post15_blocks >= 500]
print(f"\nbursts followed by >=500 new blocks within 15 min: {len(w)}; post-15-min anomaly rate > job rate in {(w.post15_rate > w.job_rate).sum()} of them; "
      f"median post15 rate {w.post15_rate.median():.3f} vs median job rate {w.job_rate.median():.3f}; median post15 late-confirmation share {w.post15_late.median():.3f} "
      f"vs all blocks {bt.late.mean():.3f}")
print(f"type-0 anomalies allocated within 15 min after a burst: {w.post15_type0.sum():,} of {int(((bt.y == 1) & (bt.Type == 0)).sum()):,}")
# share of minutes / blocks in post-burst windows
inpost = np.zeros(len(bt), bool)
for s in ev:
    inpost |= ((bt.t_start >= s) & (bt.t_start < s + pd.Timedelta(minutes=15))).values
print(f"blocks allocated within 15 min after a burst: {inpost.mean():.3f} of blocks, {bt.y[inpost].sum() / bt.y.sum():.3f} of anomalies, "
      f"{((bt.y == 1) & (bt.Type == 0))[inpost].sum() / ((bt.y == 1) & (bt.Type == 0)).sum():.3f} of type-0 anomalies; rate inside {bt.y[inpost].mean():.4f} vs outside {bt.y[~inpost].mean():.4f}")
