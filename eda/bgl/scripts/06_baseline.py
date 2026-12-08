"""Cheap window-level baselines: how separable are alert windows?

Usage: python3 -P scripts/06_baseline.py <BGL.parquet> <out_dir>

Features = per-template line counts in 5-minute windows (log1p). Time-based split:
first 60% of the time span = train, last 40% = test (no shuffling -> no leakage across time).
Tasks
  T1 detection, all lines:      does window w contain an alert line?  (features include alert templates)
  T2 detection, non-alert only: same label, but features only from NON-alert lines in w
  T3 prediction (1h ahead):     anchors = windows with no alert in the last hour; label = alert in
                                the next hour; features = non-alert template counts over the last hour
                                + hours since last alert (system-wide) + nodes logging in last hour.
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

pq, out = sys.argv[1:3]
df = pd.read_parquet(pq, columns=["ts_unix", "is_alert", "template_id", "node"])
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


B = 300
t0 = int(df.ts_unix.min())
w = ((df.ts_unix - t0) // B).to_numpy()
nw = int(w.max()) + 1
tcode = df.template_id.cat.codes.to_numpy()
nt = len(df.template_id.cat.categories)
isal = df.is_alert.to_numpy()


def mat(mask):
    return sparse.csr_matrix((np.ones(mask.sum()), (w[mask], tcode[mask])), shape=(nw, nt))


X_all = mat(np.ones(len(df), bool))
X_na = mat(~isal)
alert_w = np.bincount(w[isal], minlength=nw)
lines_w = np.bincount(w, minlength=nw)
split = int(nw * 0.6)
p(f"5-min windows in span: {nw:,}; non-empty: {(lines_w>0).sum():,}; train = first {split:,} windows (to "
  f"{pd.to_datetime(t0 + split*B, unit='s')} UTC)")


def best_f1(y, s):
    pr, rc, _ = precision_recall_curve(y, s)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = np.nanargmax(f)
    return f[i], pr[i], rc[i]


def evaluate(name, X, y, keep):
    idx = np.where(keep)[0]
    tr, te = idx[idx < split], idx[idx >= split]
    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]
    p(f"\n[{name}] train n={len(tr):,} pos={ytr.mean():.1%} | test n={len(te):,} pos={yte.mean():.1%}")
    res = {}
    lr = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
    lr.fit(Xtr, ytr)
    s = lr.predict_proba(Xte)[:, 1]
    res["logreg"] = s
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
    gb.fit(Xtr.toarray() if sparse.issparse(Xtr) else Xtr, ytr)
    s2 = gb.predict_proba(Xte.toarray() if sparse.issparse(Xte) else Xte)[:, 1]
    res["hgb"] = s2
    out_rows = []
    for m, s in res.items():
        f1, pr, rc = best_f1(yte, s)
        out_rows.append({"task": name, "model": m, "ROC_AUC": roc_auc_score(yte, s),
                         "PR_AUC": average_precision_score(yte, s), "base_rate": yte.mean(),
                         "best_F1": f1, "P@bestF1": pr, "R@bestF1": rc})
        p(f"   {m:7s} ROC-AUC {roc_auc_score(yte, s):.3f}  PR-AUC {average_precision_score(yte, s):.3f} "
          f"(base {yte.mean():.3f})  best-F1 {f1:.3f} (P {pr:.2f} R {rc:.2f})")
    return out_rows, lr


rows = []
nonempty = lines_w > 0
Xl_all = X_all.copy(); Xl_all.data = np.log1p(Xl_all.data)
Xl_na = X_na.copy(); Xl_na.data = np.log1p(Xl_na.data)
y1 = alert_w > 0
r, lr1 = evaluate("T1 detect | all templates", Xl_all, y1, nonempty)
rows += r
cats = df.template_id.cat.categories
top = np.argsort(lr1.coef_[0])[::-1][:5]
p("   top logreg weights T1: " + ", ".join(cats[i] for i in top))
# T1 rule: "window contains a template that was an alert template in TRAIN" (pure keyword lookup)
tr_lines = w < split
alert_tmpl_train = set(df.template_id[tr_lines & isal].unique())
alert_tmpl_test = set(df.template_id[~tr_lines & isal].unique())
unseen = alert_tmpl_test - alert_tmpl_train
p(f"   alert templates in train: {len(alert_tmpl_train)}, in test: {len(alert_tmpl_test)}, test-only (unseen): {len(unseen)} {sorted(unseen)}")
te_mask = ~tr_lines & isal
p(f"   test alert lines whose template never was an alert in train: {df.template_id[te_mask].isin(unseen).mean():.1%}")
rule_hit = np.bincount(w[df.template_id.isin(alert_tmpl_train).to_numpy()], minlength=nw) > 0
te_w = np.where(nonempty & (np.arange(nw) >= split))[0]
yy, rr = y1[te_w], rule_hit[te_w]
p(f"   RULE 'contains a train-alert template': precision {yy[rr].mean():.3f} recall {rr[yy].mean():.3f}")
wl = pd.Series(w[te_mask]); tl = df.template_id[te_mask].isin(unseen).to_numpy()
only_unseen = pd.Series(tl).groupby(wl.to_numpy()).all()
p(f"   test alert windows containing ONLY unseen alert templates: {only_unseen.sum()} of {len(only_unseen)}")
rows.append({"task": "T1 detect | all templates", "model": "rule: train alert-template list",
             "P@bestF1": yy[rr].mean(), "R@bestF1": rr[yy].mean(), "base_rate": yy.mean()})
r, lr2 = evaluate("T2 detect | non-alert lines only", Xl_na, y1, nonempty)
rows += r
top = np.argsort(lr2.coef_[0])[::-1][:8]
p("   top logreg weights T2: " + ", ".join(cats[i] for i in top))

# T3: prediction 1h ahead from the past hour of non-alert activity
K = 12
csum = lambda a: np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
Xd = X_na.toarray().astype(np.float32)
C = csum(Xd)
i = np.arange(nw)
past = C[i + 1] - C[np.maximum(i + 1 - K, 0)]           # last hour incl. current window
ca = np.r_[0, np.cumsum(alert_w)]
past_alert = ca[i + 1] - ca[np.maximum(i + 1 - K, 0)]
fut_alert = ca[np.minimum(i + 1 + K, nw)] - ca[i + 1]
last_alert = np.full(nw, np.nan)
la = np.nan
for j in range(nw):
    if alert_w[j] > 0:
        la = j
    last_alert[j] = la
since = np.where(np.isnan(last_alert), 1e4, (i - last_alert) * B / 3600)
node_w = df.groupby(w)["node"].nunique().reindex(range(nw), fill_value=0).to_numpy()
cn = np.r_[0, np.cumsum(node_w)]
nodes_past = cn[i + 1] - cn[np.maximum(i + 1 - K, 0)]
X3 = np.hstack([np.log1p(past), np.log1p(since)[:, None], np.log1p(nodes_past)[:, None]])
y3 = fut_alert > 0
anchor = (past_alert == 0) & (i + K < nw)
r, lr3 = evaluate("T3 predict next 1h | quiet anchors", X3, y3, anchor)
rows += r
# simple heuristics for T3 on the same test anchors
idx = np.where(anchor)[0]
te = idx[idx >= split]
for nm, s in [("hours_since_last_alert (smaller=riskier)", -since[te]),
              ("any non-alert line in last hour", (past[te].sum(1) > 0).astype(float)),
              ("non-alert line count last hour", past[te].sum(1))]:
    p(f"   heuristic '{nm}': ROC-AUC {roc_auc_score(y3[te], s):.3f} PR-AUC {average_precision_score(y3[te], s):.3f}")
    rows.append({"task": "T3 predict next 1h | quiet anchors", "model": "heuristic: " + nm,
                 "ROC_AUC": roc_auc_score(y3[te], s), "PR_AUC": average_precision_score(y3[te], s),
                 "base_rate": y3[te].mean()})
res = pd.DataFrame(rows)
res.to_csv(f"{out}/baseline_results.csv", index=False)
open(f"{out}/06_baseline.txt", "w").write("\n".join(lines))
