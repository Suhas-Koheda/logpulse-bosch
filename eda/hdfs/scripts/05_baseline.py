"""Cheap detection baselines on the per-block event-count matrix + early-detection (time-prefix) check.

Usage: python3 -P scripts/05_baseline.py <block_table.parquet> <HDFS_v1_block_events.parquet> <figdir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from sklearn.model_selection import train_test_split

bt_path, be_path, figdir = sys.argv[1:4]
bt = pd.read_parquet(bt_path).set_index("block_id")
EIDS = [f"E{i}" for i in range(1, 30)]
X = bt[EIDS].values.astype(float)
y = bt.y.values
rng = 0


def prf(yt, yp):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    return f"P={p:.3f} R={r:.3f} F1={f:.3f}"


def run_all(tr, te, name):
    print(f"\n==== split: {name}  train={tr.sum():,} blocks ({y[tr].mean():.3%} anom)  test={te.sum():,} ({y[te].mean():.3%} anom)")
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    btr, bte = bt[tr], bt[te]
    res = {}
    # rule 1: any WARN line
    res["rule: any WARN line"] = prf(yte, bte.n_warn.values > 0)
    # rule 2: templates that are (almost) anomaly-only in TRAIN
    pres = btr[EIDS] > 0
    pa = pd.Series({e: btr.y[pres[e]].mean() if pres[e].any() else np.nan for e in EIDS})
    bad = pa[pa > 0.9].index.tolist()
    rule2 = (bte[bad] > 0).any(axis=1).values
    res[f"rule: contains anomaly-only template ({len(bad)} tpls)"] = prf(yte, rule2)
    # rule 3: rule 2 OR incomplete write pipeline (fewer 'Received'/'terminating'/'blockMap updated' than replicas expected)
    incomplete = ((bte.E9 < 3) | (bte.E11 < 3) | (bte.E26 < 3)).values
    res["rule: anomaly-only template OR incomplete pipeline"] = prf(yte, rule2 | incomplete)
    # novelty: exact count vector never seen among TRAIN normal blocks
    seen = set(map(tuple, Xtr[ytr == 0].astype(int)))
    nov = np.array([tuple(v) not in seen for v in Xte.astype(int)])
    res["novelty: count-vector unseen in normal train"] = prf(yte, nov)
    # isolation forest (unsupervised)
    iso = IsolationForest(n_estimators=200, contamination=float(ytr.mean()), random_state=rng, n_jobs=8).fit(np.log1p(Xtr))
    s = -iso.score_samples(np.log1p(Xte))
    res["IsolationForest (unsupervised)"] = prf(yte, iso.predict(np.log1p(Xte)) == -1) + f" AP={average_precision_score(yte, s):.3f}"
    # logistic regression
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(np.log1p(Xtr), ytr)
    pr = lr.predict_proba(np.log1p(Xte))[:, 1]
    res["LogisticRegression (balanced)"] = prf(yte, pr > 0.5) + f" AP={average_precision_score(yte, pr):.3f}"
    # random forest
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=8, random_state=rng).fit(Xtr, ytr)
    pr = rf.predict_proba(Xte)[:, 1]
    res["RandomForest"] = prf(yte, pr > 0.5) + f" AP={average_precision_score(yte, pr):.3f}"
    for k, v in res.items():
        print(f"  {k:<55} {v}")
    imp = pd.Series(rf.feature_importances_, index=EIDS).sort_values(ascending=False).head(8)
    print("  RF top features:", imp.round(3).to_dict())
    # where do supervised models miss?
    miss = bte[(pr <= 0.5) & (yte == 1)]
    print(f"  RF false negatives: {len(miss)}; by type: {miss.Type.value_counts().head(5).to_dict()}")
    return rf


# random split
idx = np.arange(len(bt))
tr_i, te_i = train_test_split(idx, test_size=0.3, stratify=y, random_state=rng)
tr = np.zeros(len(bt), bool); tr[tr_i] = True
run_all(tr, ~tr, "random stratified 70/30")
# chronological split
cut = bt.t_start.quantile(0.7)
tr = (bt.t_start < cut).values
print(f"\nchronological cut at {cut}")
run_all(tr, ~tr, "chronological (first 70% of blocks by start time -> last 30%)")

# ---------------- early detection: only use events seen within T seconds of block allocation
be = pd.read_parquet(be_path, columns=["block_id", "timestamp", "template_id"])
be["template_id"] = be.template_id.astype(str)
be["dt"] = (be.timestamp - be.block_id.map(bt.t_start)).dt.total_seconds()
print("\n==== early detection (chronological split; RandomForest on counts of events seen within T s of allocation)")
rows = []
for T in [1, 5, 30, 60, 300, 3600, 6 * 3600, 1e9]:
    c = be[be.dt <= T].groupby(["block_id", "template_id"]).size().unstack(fill_value=0)
    c = c.reindex(index=bt.index, columns=EIDS, fill_value=0)
    Xt = c.values.astype(float)
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=8, random_state=rng).fit(Xt[tr], y[tr])
    pr = rf.predict_proba(Xt[~tr])[:, 1]
    p_, r_, f_, _ = precision_recall_fscore_support(y[~tr], pr > 0.5, average="binary", zero_division=0)
    ap = average_precision_score(y[~tr], pr)
    lines_seen = (be.dt <= T).mean()
    rows.append(dict(T_s=T, lines_seen=lines_seen, P=p_, R=r_, F1=f_, AP=ap))
    # per-type recall at this horizon
    te_bt = bt[~tr].assign(pred=pr > 0.5)
    rt = te_bt[te_bt.y == 1].groupby("Type").pred.mean()
    print(f"  T<={T:>10.0f}s  lines seen {100 * lines_seen:5.1f}%  P={p_:.3f} R={r_:.3f} F1={f_:.3f} AP={ap:.3f}  "
          f"recall by type: " + ", ".join(f"{int(k)}:{v:.2f}" for k, v in rt.items() if (te_bt[te_bt.y == 1].Type == k).sum() >= 50))
ed = pd.DataFrame(rows)

# FIGURE 4: template presence normal vs anomaly + early detection curve
pt = pd.DataFrame({"normal": (bt.loc[bt.y == 0, EIDS] > 0).mean(), "anomaly": (bt.loc[bt.y == 1, EIDS] > 0).mean()})
pt = pt.loc[(pt.normal + pt.anomaly) > 0.001].sort_values("anomaly", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
xs = np.arange(len(pt))
ax[0].bar(xs - 0.2, 100 * pt.normal, 0.4, label="normal blocks", color="#3b6ea8")
ax[0].bar(xs + 0.2, 100 * pt.anomaly, 0.4, label="anomalous blocks", color="#c0392b")
ax[0].set_xticks(xs); ax[0].set_xticklabels(pt.index, rotation=90, fontsize=8)
ax[0].set_ylabel("% of blocks containing the template")
ax[0].set_title("Which events appear in a block's trace? normal vs anomalous")
ax[0].legend(fontsize=8)
lab = ["1s", "5s", "30s", "1min", "5min", "1h", "6h", "all"]
ax[1].plot(range(len(ed)), ed.R, "o-", label="recall", color="#c0392b")
ax[1].plot(range(len(ed)), ed.P, "s-", label="precision", color="#3b6ea8")
ax[1].plot(range(len(ed)), ed.lines_seen, "^:", label="share of all log lines already seen", color="#777")
ax[1].set_xticks(range(len(ed))); ax[1].set_xticklabels(lab)
ax[1].set_xlabel("observation window after block allocation")
ax[1].set_ylim(0, 1.05)
ax[1].set_title("Early detection: RandomForest on events seen so far\n(chronological train/test split)")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig4_template_presence_and_early_detection.png"), dpi=130)
print("saved fig4")
