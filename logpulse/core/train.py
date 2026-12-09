"""Training per model (one per prediction horizon, plus one on the full trace), calibration, readable tree,
evaluation helpers. Labels enter only through core.labels (targets / known-by-cut-off)."""

from __future__ import annotations

import itertools
import re

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.tree import DecisionTreeClassifier, export_text

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": "average_precision",
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 12,
}


def model_plan(prof) -> list[dict]:
    """Models to train, derived from the profile only."""
    mode, H = prof["grouping"]["mode"], prof["horizons_s"]
    if mode == "session":
        plan = [
            {
                "name": f"h{h}",
                "offset": int(h),
                "add_end": False,
                "target_horizon": None,
                "spec": f"off{h}",
                "meaning": f"features from the first {h} s of the entity; target = final label",
            }
            for h in H
        ]
        plan.append(
            {
                "name": "full",
                "offset": None,
                "add_end": True,
                "target_horizon": None,
                "spec": "full",
                "meaning": "features from the whole entity (detection)",
            }
        )
    else:
        w = int(prof["grouping"]["window_s"])
        plan = [
            {
                "name": f"h{h}",
                "offset": w,
                "add_end": False,
                "target_horizon": int(h),
                "spec": "window",
                "meaning": f"features from the window; target = labelled line {prof['lead_margin_s']}-{h} s after it",
            }
            for h in H
        ]
        plan.append(
            {
                "name": "full",
                "offset": w,
                "add_end": False,
                "target_horizon": None,
                "spec": "window",
                "meaning": "features from the window; target = labelled line inside the window (detection)",
            }
        )
    return plan


def safe_names(names):
    return [re.sub(r"[^0-9A-Za-z_]", "_", n) for n in names]


def fit_model(X_tr, y_tr, X_va, y_va, names, max_train_normals=500_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(X_tr.shape[0])
    neg, pos = idx[y_tr == 0], idx[y_tr == 1]
    if len(neg) > max_train_normals:
        neg = rng.choice(neg, max_train_normals, replace=False)
    sel = np.sort(np.r_[neg, pos])
    dtr = lgb.Dataset(X_tr[sel], y_tr[sel], feature_name=safe_names(names), free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, free_raw_data=False)
    booster = lgb.train(
        LGB_PARAMS, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)]
    )
    raw_va = booster.predict(X_va, num_iteration=booster.best_iteration)
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_va, y_va)
    p_va = cal.predict(raw_va)
    thr = best_f1_threshold(y_va, p_va)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, class_weight="balanced", random_state=seed).fit(
        X_tr[sel], y_tr[sel]
    )
    return {
        "booster": booster,
        "calibrator": cal,
        "threshold": thr,
        "tree": tree,
        "train_rows": len(sel),
        "train_positives": len(pos),
        "best_iteration": int(booster.best_iteration or booster.current_iteration()),
    }


def predict(model, X):
    raw = model["booster"].predict(X, num_iteration=model["best_iteration"])
    return model["calibrator"].predict(raw)


def best_f1_threshold(y, p) -> float:
    if y.sum() == 0:
        return 0.5
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.nanargmax(f1))])


def scores(y, p, thr) -> dict:
    y = np.asarray(y).astype(int)
    f = p >= thr
    tp, fp, fn = int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "precision": round(pr, 4),
        "recall": round(rc, 4),
        "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
        "pr_auc": round(float(average_precision_score(y, p)), 4) if 0 < y.sum() < len(y) else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def period_spread(y, p, thr, start_ts, k=3) -> dict:
    """Metrics on k consecutive, equal-length time periods; returns per-period values and their spread."""
    lo, hi = float(np.min(start_ts)), float(np.max(start_ts)) + 1
    edges = np.linspace(lo, hi, k + 1)
    per = []
    for a, b in itertools.pairwise(edges):
        m = (start_ts >= a) & (start_ts < b)
        s = scores(y[m], p[m], thr) if m.any() else {}
        s["from"], s["to"] = int(a), int(b)
        per.append(s)
    vals = {k_: [x.get(k_) for x in per if x.get("positives", 0) > 0] for k_ in ["f1", "pr_auc", "precision", "recall"]}
    spread = {f"{k_}_min": (min(v) if v else None) for k_, v in vals.items()}
    spread.update({f"{k_}_max": (max(v) if v else None) for k_, v in vals.items()})
    spread.update({f"{k_}_std": (round(float(np.std(v)), 4) if v else None) for k_, v in vals.items()})
    return {"periods": per, "spread": spread}


def risk_level(p, thr):
    p = np.asarray(p)
    return np.where(p >= thr["high"], "High", np.where(p >= thr["medium"], "Medium", "Low"))


def tree_text(tree, names) -> str:
    return export_text(tree, feature_names=list(names), max_depth=3)


def tree_branch(tree, x_row, names) -> list[str]:
    """Readable conditions of the branch this entity follows in the depth-3 tree."""
    path = tree.decision_path(x_row)
    nodes = path.indices
    t = tree.tree_
    out = []
    xr = x_row.toarray().ravel() if hasattr(x_row, "toarray") else np.asarray(x_row).ravel()
    for n in nodes:
        if t.children_left[n] == t.children_right[n]:
            share = t.value[n][0]
            out.append(
                f"leaf: {int(t.n_node_samples[n])} training entities, anomalous share (balanced) {share[1] / max(share.sum(), 1e-9):.2f}"
            )
            break
        f, th = t.feature[n], t.threshold[n]
        out.append(f"{names[f]} = {xr[f]:g} {'<=' if xr[f] <= th else '>'} {th:g}")
    return out
