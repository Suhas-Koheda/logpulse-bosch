"""Block-level (label-level) analysis of HDFS_v1.

Usage: python3 -P scripts/03_blocks.py <HDFS_v1_block_events.parquet> <preprocessed_dir> <outdir>

Builds a per-block table (label, anomaly type, trace length, start/end time, counts per template),
validates our template assignment against loghub's Event_occurrence_matrix / Event_traces,
and studies how anomalous block traces differ from normal ones.
Writes <outdir>/block_table.parquet (one row per block) for later scripts.
"""
import os
import sys

import numpy as np
import pandas as pd

be_path, pre_dir, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
pd.set_option("display.width", 250)

be = pd.read_parquet(be_path)  # line_id, block_id, timestamp, template_id, level
be["template_id"] = be["template_id"].astype(str)
lab = pd.read_csv(os.path.join(pre_dir, "anomaly_label.csv"))
tr = pd.read_csv(os.path.join(pre_dir, "Event_traces.csv"), usecols=["BlockId", "Label", "Type", "Latency"])
print(f"labels: {len(lab):,} blocks; Event_traces rows: {len(tr):,}")
print(lab["Label"].value_counts().to_string())
lab = lab.merge(tr.rename(columns={"Label": "TraceLabel"}), on="BlockId", how="left")
print("label consistency (anomaly_label vs Event_traces):\n", pd.crosstab(lab.Label, lab.TraceLabel).to_string())

# ---------- per-block table from our own parse ----------
be["is_warn"] = (be["level"] == "WARN")
g = be.groupby("block_id", sort=False)
bt = pd.DataFrame({
    "n_lines": g.size(),
    "t_start": g["timestamp"].min(),
    "t_end": g["timestamp"].max(),
    "n_warn": g["is_warn"].sum(),
})
bt["duration_s"] = (bt.t_end - bt.t_start).dt.total_seconds()
cnt = be.groupby(["block_id", "template_id"]).size().unstack(fill_value=0)
EIDS = [f"E{i}" for i in range(1, 30)]
for e in EIDS:
    if e not in cnt.columns:
        cnt[e] = 0
cnt = cnt[EIDS]
bt = bt.join(cnt)
bt = bt.join(lab.set_index("BlockId")[["Label", "Type", "Latency"]], how="left")
print(f"blocks in our parse: {len(bt):,}; blocks without label: {bt.Label.isna().sum()}")
bt["y"] = (bt["Label"] == "Anomaly").astype(int)

# ---------- validation vs loghub preprocessed matrix ----------
om = pd.read_csv(os.path.join(pre_dir, "Event_occurrence_matrix.csv")).set_index("BlockId")
om = om.loc[bt.index, EIDS]
eq_rows = (om.values == bt[EIDS].values).all(axis=1)
print(f"\nVALIDATION: blocks whose 29 template counts equal loghub Event_occurrence_matrix: {eq_rows.sum():,}/{len(eq_rows):,} ({100 * eq_rows.mean():.3f}%)")
if not eq_rows.all():
    diff = (bt[EIDS].values - om.values)
    print("  per-template total diff (ours - loghub):", dict(zip(EIDS, diff.sum(axis=0))))
# sequence check on a sample against Event_traces Features
trf = pd.read_csv(os.path.join(pre_dir, "Event_traces.csv"), usecols=["BlockId", "Features"]).set_index("BlockId")["Features"]
samp = bt.sample(3000, random_state=0).index
seq_ours = be[be.block_id.isin(samp)].sort_values("line_id").groupby("block_id")["template_id"].agg(lambda s: "[" + ",".join(s) + "]")
same = (seq_ours == trf.loc[seq_ours.index]).mean()
print(f"VALIDATION: identical event sequence (ordering by line) for {100 * same:.2f}% of a 3,000-block sample")
del trf, om

# ---------- labels ----------
na = bt.y.sum()
print(f"\n== labels: blocks={len(bt):,} anomalous={na:,} ({100 * na / len(bt):.3f}%)")
lines_anom = bt.loc[bt.y == 1, "n_lines"].sum()
print(f"lines belonging to anomalous blocks: {lines_anom:,} ({100 * lines_anom / bt.n_lines.sum():.2f}% of lines)")
print("trace length (lines per block) by label:\n", bt.groupby("Label")["n_lines"].describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(1).to_string())
bt["n_distinct_tpl"] = (bt[EIDS] > 0).sum(axis=1)
print("distinct templates per block by label:\n", bt.groupby("Label")["n_distinct_tpl"].describe().round(2).to_string())
print("block duration (s, first->last line) by label:\n", bt.groupby("Label")["duration_s"].describe(percentiles=[.05, .5, .95]).round(0).to_string())
print("loghub 'Latency' column by label:\n", bt.groupby("Label")["Latency"].describe(percentiles=[.05, .5, .95]).round(0).to_string())
print("(duration_s == Latency for", f"{100 * (bt.duration_s == bt.Latency).mean():.2f}% of blocks)")

# ---------- WARN vs label ----------
bt["has_warn"] = bt.n_warn > 0
ct = pd.crosstab(bt.Label, bt.has_warn, margins=True)
print("\n== blocks with >=1 WARN line, by label\n", ct.to_string())
a = bt[bt.y == 1]
print(f"anomalous blocks with NO WARN line: {(~a.has_warn).sum():,} / {len(a):,} ({100 * (~a.has_warn).mean():.1f}%)")
nrm = bt[bt.y == 0]
print(f"normal blocks WITH a WARN line: {nrm.has_warn.sum():,} / {len(nrm):,} ({100 * nrm.has_warn.mean():.1f}%)")
tp = (bt.has_warn & (bt.y == 1)).sum(); fp = (bt.has_warn & (bt.y == 0)).sum(); fn = ((~bt.has_warn) & (bt.y == 1)).sum()
print(f"rule 'any WARN => anomaly': precision={tp / (tp + fp):.3f} recall={tp / (tp + fn):.3f}")
# exclude E4 (the 'Got exception while serving' WARN that is mostly benign)
warn_tpl = ["E1", "E4", "E17", "E20", "E27", "E29"]
other_warn = bt[["E1", "E17", "E20", "E27", "E29"]].sum(axis=1) > 0
tp = (other_warn & (bt.y == 1)).sum(); fp = (other_warn & (bt.y == 0)).sum(); fn = ((~other_warn) & (bt.y == 1)).sum()
print(f"rule 'any WARN except E4 => anomaly': precision={tp / (tp + fp):.3f} recall={tp / (tp + fn):.3f}")
exc_tpl = ["E4", "E7", "E10", "E12", "E14", "E17"]  # templates whose text contains 'exception'/'Exception'
has_exc = bt[exc_tpl].sum(axis=1) > 0
tp = (has_exc & (bt.y == 1)).sum(); fp = (has_exc & (bt.y == 0)).sum(); fn = ((~has_exc) & (bt.y == 1)).sum()
print(f"rule 'any line containing the word exception => anomaly': precision={tp / (tp + fp):.3f} recall={tp / (tp + fn):.3f}")

# ---------- template presence by label ----------
pres = (bt[EIDS] > 0)
rows = []
for e in EIDS:
    p_a = pres.loc[bt.y == 1, e].mean(); p_n = pres.loc[bt.y == 0, e].mean()
    n_present = pres[e].sum()
    p_anom_given = bt.loc[pres[e], "y"].mean() if n_present else np.nan
    rows.append((e, n_present, p_n, p_a, p_anom_given, bt.loc[bt.y == 0, e].mean(), bt.loc[bt.y == 1, e].mean()))
pt = pd.DataFrame(rows, columns=["tpl", "blocks_with", "pres_normal", "pres_anom", "P(anom|present)", "mean_cnt_normal", "mean_cnt_anom"]).set_index("tpl")
from sklearn.metrics import mutual_info_score
pt["MI_bits"] = [mutual_info_score(bt.y, pres[e]) / np.log(2) for e in EIDS]
pt = pt.sort_values("MI_bits", ascending=False)
print("\n== template presence by label (sorted by mutual information with label)\n", pt.round(4).to_string())
pt.to_csv(os.path.join(outdir, "template_presence_by_label.csv"))

# canonical normal trace signature
sig_cols = EIDS
keyed = pd.Series([tuple(r) for r in bt[sig_cols].values], index=bt.index)
for lbl in ["Normal", "Anomaly"]:
    vc = keyed[bt.Label == lbl].value_counts()
    print(f"\n{lbl}: {vc.size:,} distinct count-vectors; top 5 cover {100 * vc.head(5).sum() / vc.sum():.1f}%")
    for k, n in vc.head(6).items():
        desc = " ".join(f"{e}x{c}" for e, c in zip(sig_cols, k) if c)
        print(f"   {n:>7,} ({100 * n / vc.sum():5.1f}%)  {desc}")
overlap = set(keyed[bt.y == 1].unique()) & set(keyed[bt.y == 0].unique())
amb = bt[keyed.isin(overlap)]
print(f"\ncount-vectors seen under BOTH labels: {len(overlap):,}; anomalous blocks sharing a vector with some normal block: "
      f"{amb.y.sum():,} ({100 * amb.y.sum() / na:.1f}% of anomalies); normal blocks in those vectors: {(amb.y == 0).sum():,}")

# deviation of core write/replicate counts in anomalies
print("\n== core 'write pipeline' counts (normal block = 3 replicas)")
for e in ["E5", "E11", "E9", "E26", "E21", "E23"]:
    print(e, "normal:", bt.loc[bt.y == 0, e].value_counts(normalize=True).head(4).round(3).to_dict(),
          "| anomaly:", bt.loc[bt.y == 1, e].value_counts(normalize=True).head(4).round(3).to_dict())
a = bt[bt.y == 1]
print(f"anomalies with E26 (blockMap updated) count < E5 (receiving) count: {(a.E26 < a.E5).mean():.3f}; normals: {(nrm.E26 < nrm.E5).mean():.3f}")
print(f"anomalies with E11 (PacketResponder terminating) < E5: {(a.E11 < a.E5).mean():.3f}; normals: {(nrm.E11 < nrm.E5).mean():.3f}")
print(f"anomalies with E21 (Deleting block) > E23 (added to invalidSet): {(a.E21 < a.E23).mean():.3f} [E21<E23]; normals: {(nrm.E21 < nrm.E23).mean():.3f}")

# ---------- anomaly types ----------
print("\n== anomaly 'Type' codes (from Event_traces.csv; meaning undocumented). Signature = templates most enriched vs normal")
base = pres.loc[bt.y == 0].mean()
for t, grp in a.groupby("Type"):
    pr = (grp[EIDS] > 0).mean()
    lift = (pr - base).sort_values(ascending=False)
    miss = (pr - base).sort_values().head(2)
    top = ", ".join(f"{e}:{pr[e]:.2f}(n{base[e]:.2f})" for e in lift.index[:3] if lift[e] > 0.05)
    low = ", ".join(f"{e}:{pr[e]:.2f}(n{base[e]:.2f})" for e in miss.index if miss[e] < -0.05)
    print(f" type {int(t):>2}: {len(grp):>5,} blocks  noWARN={100 * (grp.n_warn == 0).mean():5.1f}%  len_med={grp.n_lines.median():.0f}  "
          f"MORE: {top} | LESS: {low}")

bt = bt.drop(columns=[c for c in ["has_warn"] if c in bt.columns])
bt.reset_index(names="block_id").to_parquet(os.path.join(outdir, "block_table.parquet"), index=False)
print("\nwrote block_table.parquet")
