"""Drift check on a query batch, against the statistics stored at onboarding. Never retrains.

  unseen_share   share of the batch's events whose template matched nothing mined at onboarding
  js_divergence  Jensen-Shannon divergence (base 2, 0..1) between the batch's template distribution and the
                 stored training distribution
If either passes its threshold, the result says "re-onboarding recommended".

The divergence threshold is learned at onboarding (reference()): random windows of the TRAINING period, at several
lengths, are compared with the training distribution, and the 99th percentile per window size becomes the threshold
for batches of that size. Short batches naturally differ more from the long-run mix, so a fixed number misfires.
The profile's drift_thresholds.js_divergence remains a floor.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import storage
from .features import _entity_events
from .templating import UNSEEN


def js_divergence(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1.0, sum(q.values()) or 1.0
    js = 0.0
    for k in keys:
        a, b = p.get(k, 0.0) / sp, q.get(k, 0.0) / sq
        m = (a + b) / 2
        if a > 0:
            js += 0.5 * a * math.log2(a / m)
        if b > 0:
            js += 0.5 * b * math.log2(b / m)
    return max(0.0, min(1.0, js))


def reference(dataset: str, train_end: int, template_freq: dict, durations=(300, 3600, 21600), n=60, seed=0) -> dict:
    """Natural variability of the template mix inside the training period, per window length."""
    con = storage.connect()
    lo = con.execute(f"SELECT min(ts) FROM {storage.scan(_entity_events(dataset))}").fetchall()[0][0]
    rng = np.random.default_rng(seed)
    rows = []
    for d in durations:
        if train_end - lo <= d:
            continue
        js, ev = [], []
        for s0 in rng.integers(lo, train_end - d, n):
            df = con.execute(f"""SELECT template_id, count(*) AS n FROM {storage.scan(_entity_events(dataset))}
                                 WHERE ts >= {int(s0)} AND ts < {int(s0) + d} GROUP BY 1""").df()
            if df.n.sum() < 50:
                continue
            js.append(js_divergence(dict(zip(df.template_id, df.n.astype(float), strict=False)), template_freq))
            ev.append(int(df.n.sum()))
        if js:
            rows.append(
                {
                    "duration_s": int(d),
                    "windows": len(js),
                    "events_median": int(np.median(ev)),
                    "js_p50": round(float(np.quantile(js, 0.5)), 4),
                    "js_p95": round(float(np.quantile(js, 0.95)), 4),
                    "js_p99": round(float(np.quantile(js, 0.99)), 4),
                }
            )
    return {"method": "random training-period windows vs the training template distribution", "rows": rows}


def threshold_for(events: int, ref: dict | None, floor: float) -> float:
    """99th-percentile divergence of training windows with the closest event count (log scale); never below floor."""
    if not ref or not ref.get("rows") or events <= 0:
        return floor
    best = min(ref["rows"], key=lambda r: abs(math.log(max(r["events_median"], 1)) - math.log(events)))
    return max(floor, best["js_p99"])


def check(
    dataset: str,
    entities: pd.DataFrame,
    template_freq: dict,
    thresholds: dict,
    now_ts=None,
    min_events: int = 500,
    ref: dict | None = None,
) -> dict:
    """entities: entity_id column. Uses the entities' events seen so far (ts <= now_ts if given)."""
    con = storage.connect()
    con.register("sel", entities[["entity_id"]].drop_duplicates())
    cond = "" if now_ts is None else f"WHERE x.ts <= {int(now_ts)}"
    df = con.execute(f"""SELECT x.template_id, count(*) AS n FROM {storage.scan(_entity_events(dataset))} x
                         JOIN sel USING (entity_id) {cond} GROUP BY 1""").df()
    total = int(df.n.sum()) if len(df) else 0
    unseen = int(df.n[df.template_id == UNSEEN].sum()) if total else 0
    out = {
        "events": total,
        "unseen_events": unseen,
        "unseen_share": round(unseen / total, 4) if total else 0.0,
        "js_divergence": None,
        "thresholds": thresholds,
        "min_events_for_divergence": min_events,
        "re_onboarding_recommended": False,
        "reasons": [],
    }
    if total >= min_events:
        out["js_divergence"] = round(
            js_divergence(dict(zip(df.template_id, df.n.astype(float), strict=False)), template_freq), 4
        )
    if total and out["unseen_share"] > thresholds.get("unseen_share", 1.0):
        out["reasons"].append(f"unseen-template share {out['unseen_share']:.3f} > {thresholds['unseen_share']}")
    js_thr = threshold_for(total, ref, thresholds.get("js_divergence", 1.0))
    out["js_threshold_used"] = round(js_thr, 4)
    out["js_threshold_source"] = (
        "learned from training windows of similar size" if ref and ref.get("rows") else "profile"
    )
    if out["js_divergence"] is not None and out["js_divergence"] > js_thr:
        out["reasons"].append(f"template-frequency shift (JS divergence) {out['js_divergence']:.3f} > {js_thr:.3f}")
    if out["reasons"]:
        out["re_onboarding_recommended"] = True
        out["message"] = "re-onboarding recommended (nothing was retrained)"
    return out
