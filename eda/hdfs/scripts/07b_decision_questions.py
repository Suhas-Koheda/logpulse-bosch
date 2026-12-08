"""Decision questions Q1-Q4, Q6 (+ node build-up evidence) for choosing the HDFS prediction target.

Usage: python3 -P scripts/07b_decision_questions.py <HDFS_v1.parquet> <HDFS_v1_blocks.parquet> <HDFS_v1_block_events.parquet> <outdir>

Notes on node identity (important):
  * E26 'blockMap updated: <IP>:50010 is added to blk' = NameNode's record of a replica on that datanode (authoritative).
  * E5  'Receiving block ... src: /<IP>:p dest: /<IP>:p' -> src and dest are always identical and equal the UPSTREAM
    sender of that pipeline hop (client/previous datanode), not the receiving node. Used only as "involved node".
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pq, blocks_pq, be_pq, outdir = sys.argv[1:5]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
bt = pd.read_parquet(blocks_pq).set_index("block_id")
bt["Type"] = bt.Type.fillna(-1).astype(int)
P = bt.y.mean()
OUT4 = ["10.251.106.10", "10.251.39.160", "10.251.123.33", "10.251.107.50"]
ANOM_IND = ["E1", "E7", "E8", "E10", "E12", "E13", "E14", "E15", "E17", "E19", "E20", "E24", "E27", "E28", "E29"]
EIDS = [f"E{i}" for i in range(1, 30)]

L = pd.read_parquet(pq, columns=["timestamp", "pid", "template_id", "block_id", "content", "level"],
                    filters=[("template_id", "in", ["E5", "E26", "E9", "E11", "E4", "E17", "E27", "E28"])])
L["template_id"] = L.template_id.astype(str)
e5 = L[L.template_id == "E5"].copy(); e5["node"] = e5.content.str.extract(r"src: /([\d.]+):")[0]
e26 = L[L.template_id == "E26"].copy(); e26["node"] = e26.content.str.extract(r"updated: ([\d.]+):")[0]
e9 = L[L.template_id == "E9"].copy(); e9["frm"] = e9.content.str.extract(r"from /([\d.]+)")[0]
e11 = L[L.template_id == "E11"].copy(); e11["idx"] = e11.content.str.extract(r"PacketResponder (\d+)")[0].astype(float)
wn = L[L.template_id.isin(["E4", "E17", "E27", "E28"])].copy()
wn["node"] = np.where(wn.template_id.isin(["E27", "E28"]), wn.content.str.extract(r" on ([\d.]+):")[0],
                      wn.content.str.extract(r"^([\d.]+):")[0])
del L
allwarn = pd.read_parquet(pq, columns=["timestamp", "level"], filters=[("level", "==", "WARN")])

TS0 = bt.t_start.min().floor("min"); TS1 = bt.t_end.max().floor("min")
MINS = pd.date_range(TS0, TS1, freq="min")
bt["m"] = bt.t_start.dt.floor("min")
nb = bt.groupby("m").size().reindex(MINS, fill_value=0)
na = bt.groupby("m").y.sum().reindex(MINS, fill_value=0)

# involvement: union of E26 replica nodes and E5 (sender) IPs
inv = pd.concat([e5[["block_id", "node"]], e26[["block_id", "node"]]]).drop_duplicates()
inv["y"] = inv.block_id.map(bt.y); inv["t_start"] = inv.block_id.map(bt.t_start); inv["Type"] = inv.block_id.map(bt.Type)

print("=" * 30, "Q1 clustering")
exp_var = (nb * P * (1 - P)).sum(); obs_var = ((na - nb * P) ** 2).sum()
print(f"overdispersion of per-minute anomaly onsets: {obs_var / exp_var:.2f}")
srt = na.sort_values(ascending=False)
print(f"top 120 minutes: {srt.head(120).sum() / na.sum():.3f} of anomalies, {nb[srt.head(120).index].sum() / nb.sum():.3f} of blocks")
thr = na[na > 0].quantile(0.95)
hot = pd.Series(na[na >= thr].index)
g = (hot.diff() > pd.Timedelta(minutes=30)).cumsum()
eps = pd.DataFrame({"t": hot.values, "g": g.values}).groupby("g").t.agg(first="min", last="max", hot_minutes="size")
rows = []
for _, r in eps.iterrows():
    w = bt[(bt.t_start >= r["first"]) & (bt.t_start < r["last"] + pd.Timedelta(minutes=1))]
    rows.append(dict(first=r["first"], last=r["last"], dur_min=int((r["last"] - r["first"]).total_seconds() / 60) + 1,
                     hot_minutes=r.hot_minutes, blocks=len(w), anom=int(w.y.sum()), rate=round(w.y.mean(), 4),
                     main_types=",".join(map(str, w[w.y == 1].Type.value_counts().head(2).index))))
E = pd.DataFrame(rows)
in_ep = np.zeros(len(bt), bool)
for _, r in E.iterrows():
    in_ep |= ((bt.t_start >= r["first"]) & (bt.t_start < r["last"] + pd.Timedelta(minutes=1))).values
print(f"episode threshold: >= {thr:.0f} anomaly onsets/min (p95 of minutes with any); episodes (hot minutes merged if gap <= 30 min): {len(E)}")
print(E.to_string())
print(f"anomalous blocks allocated inside episode spans: {bt.y[in_ep].sum():,} / {bt.y.sum():,} = {bt.y[in_ep].sum() / bt.y.sum():.3f}; "
      f"blocks inside: {in_ep.mean():.3f}; time inside: {E.dur_min.sum() / len(MINS):.3f}")
b10 = bt.set_index("t_start").resample("10min").y.agg(["size", "sum"])
hotbins = b10[(b10["size"] >= 1000) & (b10["sum"] / b10["size"] >= 2 * P)].index
in_hot10 = bt.t_start.dt.floor("10min").isin(hotbins)
print(f"alt. definition - 10-min bins with rate >= 2x overall ({2 * P:.3%}) and >=1000 blocks: {len(hotbins)} bins hold "
      f"{bt.y[in_hot10].sum() / bt.y.sum():.3f} of anomalies and {in_hot10.mean():.3f} of blocks")
E.to_csv(os.path.join(outdir, "q1_episodes.csv"), index=False)
touch = inv[inv.node.isin(OUT4)].block_id.unique()
bt["touch4"] = bt.index.isin(touch)
print(f"\nblocks involving >=1 of the 4 outlier nodes: anomalous {bt.touch4[bt.y == 1].mean():.3f} ({bt.touch4[bt.y == 1].sum():,}), "
      f"normal {bt.touch4[bt.y == 0].mean():.3f}; anomaly rate of touching blocks {bt.y[bt.touch4].mean():.4f} vs others {bt.y[~bt.touch4].mean():.4f}")
excess = bt.y[bt.touch4].sum() - bt.touch4.sum() * bt.y[~bt.touch4].mean()
print(f"excess anomalies attributable to the 4 nodes (vs rate of non-touching blocks): {excess:,.0f} = {excess / bt.y.sum():.3f} of all anomalies")
print("share involving the 4 nodes, by type:", bt[bt.y == 1].groupby("Type").touch4.mean().loc[[5, 31, 3, 0, 4, 1, 21, 7]].round(3).to_dict())
for n in OUT4:
    s = inv[inv.node == n]
    print(f"  {n}: anomalous blocks involving it {s.y.sum():,} ({s.y.sum() / bt.y.sum():.3f} of all anomalies), node rate {s.y.mean():.3f}")
# hourly per-node rates (E26 or E5 involvement)
inv["h"] = inv.t_start.dt.floor("h")
hr = inv.groupby(["h", "node"]).y.agg(["size", "mean"]).reset_index()
hr = hr[hr["size"] >= 30]
med = hr.groupby("h")["mean"].median().rename("median_node_rate")
hr = hr.merge(med, on="h")
print("peak hours of the 4 nodes (blocks involving node in that hour, its anomaly rate, cluster median node rate):")
for n in OUT4:
    t = hr[hr.node == n].sort_values("mean", ascending=False).head(4)
    print(f"  {n}: " + "; ".join(f"{r.h:%m-%d %H}h n={r['size']} rate={r['mean']:.2f} (median {r.median_node_rate:.3f})" for _, r in t.iterrows()))

print("\n" + "=" * 30, "Q2 precursors per episode (old 7-episode onsets)")
ep_t0 = hot[np.r_[True, (hot.diff() > pd.Timedelta(minutes=30)).values[1:]]].tolist()
# --- per-minute signals
warn_m = allwarn.timestamp.dt.floor("min").value_counts().reindex(MINS, fill_value=0).astype(float)
S = {}
S["cluster WARN lines/min"] = warn_m.rolling(5, min_periods=1).mean()
nrm = bt[(bt.y == 0) & bt.write_s.notna()]
done = (nrm.t_start + pd.to_timedelta(nrm.write_s, unit="s")).dt.floor("min")
wl_m = nrm.write_s.groupby(done.values).median().reindex(MINS)
S["normal-block write latency (median, s)"] = wl_m.rolling(5, min_periods=1).median()
f26 = e26.groupby(["block_id", "node"]).timestamp.min().reset_index()
f26["lag"] = (f26.timestamp - f26.block_id.map(bt.t_start)).dt.total_seconds()
c120 = f26[f26.lag <= 120].groupby("block_id").size().reindex(bt.index, fill_value=0)
late_blk = (3 - c120.clip(upper=3)) / 3
obs = (bt.t_start + pd.Timedelta(seconds=120)).dt.floor("min")
ls_sum = late_blk.groupby(obs.values).sum().reindex(MINS, fill_value=0)
ls_cnt = late_blk.groupby(obs.values).size().reindex(MINS, fill_value=0)
S["cluster late-confirmation share"] = (ls_sum.rolling(5, min_periods=1).sum() / ls_cnt.rolling(5, min_periods=1).sum().replace(0, np.nan))
S["anomaly onsets/min (persistence)"] = na.astype(float).rolling(10, min_periods=1).mean()


def node_signals(n):
    blocks = inv[inv.node == n].block_id.unique()
    sub = bt.loc[blocks]
    lagn = f26[f26.node == n].set_index("block_id").lag.reindex(blocks)
    late = (lagn.isna() | (lagn > 120)).astype(float)
    o = (sub.t_start + pd.Timedelta(seconds=120)).dt.floor("min")
    s_ = late.groupby(o.values).sum().reindex(MINS, fill_value=0); c_ = late.groupby(o.values).size().reindex(MINS, fill_value=0)
    out = {"node late-confirmation share": s_.rolling(10, min_periods=1).sum() / c_.rolling(10, min_periods=1).sum().replace(0, np.nan)}
    fn = f26[f26.node == n]
    out["node confirmation latency (median, s)"] = fn.lag.groupby(fn.timestamp.dt.floor("min").values).median().reindex(MINS).rolling(10, min_periods=1).median()
    out["node WARN lines (E4/E17/E27/E28)/10min"] = wn[wn.node == n].timestamp.dt.floor("min").value_counts().reindex(MINS, fill_value=0).astype(float).rolling(10, min_periods=1).sum()
    return out


def b95_series(s):
    # baseline at minute t = p95 of the signal over [t-360, t-61] minutes
    return s.shift(61).rolling(300, min_periods=30).quantile(0.95)


def assess(s, b95, t0):
    b = b95.get(t0, np.nan)
    if not np.isfinite(b):
        return "no baseline"
    look = s.loc[t0 - pd.Timedelta(minutes=60): t0 - pd.Timedelta(minutes=1)]
    ex = (look > b).fillna(False).values
    if ex.sum() == 0:
        return "no (0/60)"
    run = 0
    for v in ex[::-1]:
        if v: run += 1
        else: break
    first = 60 - np.argmax(ex)
    return f"yes {ex.sum()}/60, first {first} min before" + (f", sustained {run} min up to onset" if run else ", not at onset")


rows = []
fa = {}
for name, s in S.items():
    b = b95_series(s)
    act = nb.rolling(60, min_periods=1).sum() > 0
    fa[name] = ((s > b) & b.notna() & act).sum() / (b.notna() & act).sum()
for t0 in ep_t0:
    w = bt[(bt.y == 1) & (bt.t_start >= t0) & (bt.t_start < t0 + pd.Timedelta(minutes=10))]
    topn = inv[inv.block_id.isin(w.index)].node.value_counts()
    tn = topn.index[0]
    row = {"onset": t0, "dom_type": int(w.Type.mode().iloc[0]), "top_node(share of 10-min anomalies)": f"{tn} ({topn.iloc[0] / len(w):.2f})",
           "blocks_prev60min": int(nb.loc[t0 - pd.Timedelta(minutes=60): t0 - pd.Timedelta(minutes=1)].sum()),
           "anom_prev60min": int(na.loc[t0 - pd.Timedelta(minutes=60): t0 - pd.Timedelta(minutes=1)].sum())}
    for name, s in S.items():
        row[name] = assess(s, b95_series(s), t0)
    for name, s in node_signals(tn).items():
        row[name] = assess(s, b95_series(s), t0)
    rows.append(row)
Q2 = pd.DataFrame(rows)
for _, r in Q2.iterrows():
    print(f"\nonset {r.onset}  dominant type {r.dom_type}  top node {r['top_node(share of 10-min anomalies)']}  blocks/anoms in prev 60 min: {r.blocks_prev60min}/{r.anom_prev60min}")
    for c in Q2.columns[5:]:
        print(f"   {c:<45} {r[c]}")
Q2.to_csv(os.path.join(outdir, "q2_precursors.csv"), index=False)
print("\nfalse-alarm base rate: share of active minutes where each cluster signal exceeds its trailing-6h p95:",
      {k: round(v, 3) for k, v in fa.items()})

print("\n" + "=" * 30, "Q3 anomalies made only of normal-compatible templates")
cut = bt.t_start.quantile(0.7)
for label, nmask in [("train normals (t_start < %s)" % cut, (bt.y == 0) & (bt.t_start < cut)), ("all normals", bt.y == 0)]:
    pres = (bt.loc[nmask, EIDS] > 0).sum()
    strict = pres[pres > 0].index.tolist()
    practical = pres[pres >= 0.001 * nmask.sum()].index.tolist()
    seen = set(map(tuple, bt.loc[nmask, EIDS].values))
    for dname, S_ in [("strict: in >=1 normal block", strict), ("practical: in >=0.1% of normal blocks", practical)]:
        A = bt[bt.y == 1]
        only = ~(A[[e for e in EIDS if e not in S_]] > 0).any(axis=1)
        Ao = A[only]
        ident = pd.Series([tuple(v) in seen for v in Ao[EIDS].values], index=Ao.index)
        incomplete = (Ao[["E9", "E11", "E26"]].min(axis=1) < 3)
        incomplete_lt_e5 = (Ao.E9 < Ao.E5) | (Ao.E11 < Ao.E5) | (Ao.E26 < Ao.E5)
        cat = np.where(ident, "identical to a normal count vector", np.where(incomplete, "incomplete pipeline (E9/E11/E26 < 3)", "extra/repeated events (complete, unseen vector)"))
        print(f"\n[{label}] [{dname}] normal-compatible templates ({len(S_)}): {','.join(sorted(S_, key=lambda x: int(x[1:])))}")
        print(f"  anomalies with ONLY normal-compatible templates: {only.sum():,} / {len(A):,} = {only.mean():.3f}")
        vc = pd.Series(cat).value_counts()
        for k, v in vc.items():
            print(f"    {k:<50} {v:>6,}  ({v / len(A):.3f} of all anomalies, {v / len(Ao):.3f} of this group)")
        print(f"    (alt. incomplete definition E9/E11/E26 < E5: {incomplete_lt_e5.sum():,} of group; normal blocks matching it: "
              f"{((bt.E9 < bt.E5) | (bt.E11 < bt.E5) | (bt.E26 < bt.E5))[bt.y == 0].mean():.4f} vs min<3 rule: {(bt.loc[bt.y == 0, ['E9', 'E11', 'E26']].min(axis=1) < 3).mean():.5f})")
        print("    types in group:", Ao.Type.value_counts().head(8).to_dict())
        ex = Ao[cat == "extra/repeated events (complete, unseen vector)"]
        if len(ex):
            mx = bt.loc[nmask, EIDS].max()
            over = (ex[EIDS] > bt.loc[nmask, EIDS].quantile(0.999)).sum().sort_values(ascending=False).head(6)
            print("    extra/repeated: templates most often above normal p99.9 count:", over.to_dict())

print("\n" + "=" * 30, "Q4 time thirds")
T_end = pd.Timestamp(bt.t_end.max()); T_beg = pd.Timestamp(bt.t_start.min())
edges = [T_beg + k * (T_end - T_beg) / 3 for k in range(4)]
print("thirds boundaries:", [str(e.floor("s")) for e in edges])
be = pd.read_parquet(be_pq, columns=["block_id", "timestamp", "template_id"])
be["template_id"] = be.template_id.astype(str)
first_ind = be[be.template_id.isin(ANOM_IND)].groupby("block_id").timestamp.min()
bt["first_ind"] = first_ind
reads = be[be.template_id.isin(["E3", "E4"])]
big_types = [5, 31, 3, 0, 4, 1, 21, 7]


def describe_split(edges, label):
    print(f"\n-- {label}: " + " | ".join(f"[{a:%m-%d %H:%M}, {b:%m-%d %H:%M})" for a, b in zip(edges[:-1], edges[1:])))
    out = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        last = k == len(edges) - 2
        m = (bt.t_start >= a) & ((bt.t_start < b) | (last & (bt.t_start <= b)))
        s = bt[m]
        r = {"part": k + 1, "blocks": len(s), "anom": int(s.y.sum()), "rate": round(s.y.mean(), 4) if len(s) else np.nan}
        for t in big_types:
            r[f"t{t}"] = int(((s.y == 1) & (s.Type == t)).sum())
        r["t_other"] = int(((s.y == 1) & ~s.Type.isin(big_types)).sum())
        r["episodes(t0)"] = sum(a <= t < b for t in ep_t0)
        r["episodes(span overlaps)"] = int(((E["last"] >= a) & (E["first"] < b)).sum())
        if not last:
            an = s[s.y == 1]
            r["anom_reveal_after_boundary"] = int((an.first_ind > b).sum())
            r["anom_trace_ends_after_boundary"] = int((an.t_end > b).sum())
            r["normal_trace_ends_after_boundary"] = int((s[s.y == 0].t_end > b).sum())
        rd = reads[(reads.timestamp >= a) & (reads.timestamp < b)]
        r["E3_lines"] = int((rd.template_id == "E3").sum()); r["E4_lines"] = int((rd.template_id == "E4").sum())
        out.append(r)
    o = pd.DataFrame(out)
    print(o.to_string(index=False))
    return o


q4 = describe_split(edges, "equal thirds of the time span")
q4.to_csv(os.path.join(outdir, "q4_thirds.csv"), index=False)
# idle gaps in block allocation (>= 45 min with < 10 blocks)
act = nb.rolling(1).sum()
idle = (nb < 1)
runs = (idle != idle.shift()).cumsum()
gaps = [(grp.index[0], grp.index[-1], len(grp)) for _, grp in nb[idle].groupby(runs[idle])]
gaps = [gp for gp in gaps if gp[2] >= 45]
print("\nidle gaps in block allocation (>=45 consecutive minutes with zero new blocks):")
for gp in gaps:
    print(f"   {gp[0]} -> {gp[1]} ({gp[2]} min)")
for cand in [[T_beg, pd.Timestamp("2008-11-10 10:00"), pd.Timestamp("2008-11-11 01:00"), T_end],
             [T_beg, pd.Timestamp("2008-11-10 18:00"), pd.Timestamp("2008-11-11 01:00"), T_end],
             [T_beg, pd.Timestamp("2008-11-10 18:00"), pd.Timestamp("2008-11-11 06:00"), T_end]]:
    describe_split(cand, "candidate boundaries")

print("\n" + "=" * 30, "Q6 one-second resolution vs per-node write durations")
f26["y"] = f26.block_id.map(bt.y)
fn = f26[f26.y == 0]
print(f"replica confirmations (E22 -> node's first E26), normal blocks: n={len(fn):,}; median {fn.lag.median():.0f} s, IQR {fn.lag.quantile(.25):.0f}-{fn.lag.quantile(.75):.0f} s")
print(f"share of normal-block confirmation lags at 0 s: {(fn.lag == 0).mean():.4f}; 0-2 s: {(fn.lag <= 2).mean():.4f}; <=10 s: {(fn.lag <= 10).mean():.4f}")
pn = fn.groupby("node").lag.agg(n="size", median="median", p25=lambda s: s.quantile(.25), p75=lambda s: s.quantile(.75))
pn["iqr"] = pn.p75 - pn.p25
print(f"per-node (normal blocks, {len(pn)} nodes): medians min {pn['median'].min():.0f} / p5 {pn['median'].quantile(.05):.0f} / median {pn['median'].median():.0f} / p95 {pn['median'].quantile(.95):.0f} / max {pn['median'].max():.0f} s; "
      f"IQR of node medians {pn['median'].quantile(.75) - pn['median'].quantile(.25):.1f} s; within-node IQR median {pn.iqr.median():.0f} s (range {pn.iqr.min():.0f}-{pn.iqr.max():.0f})")
print("  nodes with highest normal-block median lag:", pn.sort_values("median", ascending=False).head(5)[["n", "median", "p25", "p75"]].to_dict("index"))
print("  the 4 outlier nodes (normal blocks):", pn.loc[OUT4, ["n", "median", "p25", "p75"]].to_dict("index"))
pn.to_csv(os.path.join(outdir, "q6_node_confirmation_lag.csv"))
# 10.251.123.33 episode window
n = "10.251.123.33"
fx = f26[f26.node == n].copy(); fx["bin"] = fx.block_id.map(bt.t_start).dt.floor("10min")
w = fx[(fx.bin >= "2008-11-10 10:00") & (fx.bin <= "2008-11-10 12:20")].groupby("bin").lag.agg(n="size", median="median", p75=lambda s: s.quantile(.75), share_gt120=lambda s: (s > 120).mean())
print(f"\n{n} confirmation lag per 10-min bin (all its replicas), 10:00-12:20 on 11-10:\n", w.round(2).T.to_string())
# E5 -> E9 per replica via thread ids (PacketResponder pid == DataXceiver pid + 1?)
k5 = e5[["block_id", "pid", "timestamp", "node"]].rename(columns={"timestamp": "t5", "node": "sender"})
k9 = e9[["block_id", "pid", "timestamp", "frm"]].rename(columns={"timestamp": "t9"})
k9["pid5"] = k9.pid - 1
pair = k9.merge(k5, left_on=["block_id", "pid5"], right_on=["block_id", "pid"], how="left", suffixes=("", "_5"))
print(f"\nE9 lines paired to an E5 line of the same block with pid(E9) = pid(E5)+1: {pair.t5.notna().mean():.3f}; "
      f"paired with matching IP (E9 'from' == E5 src): {(pair.frm == pair.sender).mean():.3f}")
pair = pair.dropna(subset=["t5"])
pair["d"] = (pair.t9 - pair.t5).dt.total_seconds()
pair["y"] = pair.block_id.map(bt.y)
idx = e11[["block_id", "pid", "idx"]].drop_duplicates(["block_id", "pid"])
pair = pair.merge(idx, on=["block_id", "pid"], how="left")
pn5 = pair[pair.y == 0]
print(f"E5->E9 duration per replica (normal blocks): n={len(pn5):,} median {pn5.d.median():.0f} s IQR {pn5.d.quantile(.25):.0f}-{pn5.d.quantile(.75):.0f}; "
      f"share 0-2 s: {(pn5.d <= 2).mean():.4f}; negative: {(pn5.d < 0).mean():.4f}")
print("  by pipeline position (PacketResponder index 2=first datanode, 0=last):", pn5.groupby("idx").d.median().to_dict())

print("\n" + "=" * 30, "node build-up evidence (node x 10-min bins, E26 replicas)")
f26["bin"] = f26.block_id.map(bt.t_start).dt.floor("10min")
f26["slow"] = f26.lag > 120
nbins = f26.groupby(["node", "bin"]).agg(n=("y", "size"), anom=("y", "mean"), slow=("slow", "mean")).reset_index()
full = []
for nd, gq in nbins.groupby("node"):
    gq = gq.set_index("bin").reindex(pd.date_range(nbins.bin.min(), nbins.bin.max(), freq="10min"))
    gq["node"] = nd
    full.append(gq)
F = pd.concat(full).rename_axis("bin").reset_index()
F = F.sort_values(["node", "bin"])
for c in ["n", "anom", "slow"]:
    F[c + "_prev"] = F.groupby("node")[c].shift(1)
    F[c + "_prev2"] = F.groupby("node")[c].shift(2)
V = F[(F.n >= 10) & (F.n_prev >= 10)]
hotb = V.anom >= 0.5
print(f"node-bins (n>=10 replicas, previous bin also active): {len(V):,}; hot (>=50% anomalous): {hotb.sum():,} ({hotb.mean():.4f})")
print(f"P(hot at t+1 | hot at t) = {(V[V.anom_prev >= 0.5].anom >= 0.5).mean():.3f}; P(hot | not hot before) = {(V[V.anom_prev < 0.5].anom >= 0.5).mean():.4f}")
on = V[V.anom_prev < 0.2].copy()
on["onset"] = on.anom >= 0.5
print(f"onsets (hot bin after a bin < 20% anomalous): {on.onset.sum()} out of {len(on):,} candidate bins")
for c in ["anom_prev", "slow_prev"]:
    print(f"   AUC of {c} for predicting onset in next 10 min: {roc_auc_score(on.onset, on[c].fillna(0)):.3f}; "
          f"median among onsets {on.loc[on.onset, c].median():.3f} vs non-onsets {on.loc[~on.onset, c].median():.3f}")
print("onset list (node, bin, prev anomaly share, prev slow share, prev2 anomaly share):")
print(on[on.onset][["node", "bin", "n", "anom", "anom_prev", "slow_prev", "anom_prev2"]].round(2).to_string(index=False))
# how much of all anomalous replicas sit in hot node-bins?
fa_ = f26[f26.y == 1].merge(F[["node", "bin", "n", "anom"]], on=["node", "bin"], how="left")
blk_hot = fa_[(fa_.n >= 10) & (fa_.anom >= 0.5)].block_id.unique()
print(f"anomalous blocks with >=1 replica on a node in a hot node-bin: {len(blk_hot):,} / {bt.y.sum():,} = {len(blk_hot) / bt.y.sum():.3f}")
