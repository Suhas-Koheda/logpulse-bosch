"""Cross-dataset pattern study: which anomaly patterns hold across HDFS_v1, BGL and OpenStack?

Every dataset is reduced to the same generic shape, then the same tests run on all of them.

  units    one row per labelled unit: unit, start, end, label, split (train/test), max_sev, tset (sorted template set),
           surprise (rarest template, -log10 train frequency), has_unseen (template never seen in train), entities
  windows  one row per 10-minute window: n_lines, n_warn (warning/error-level lines below the top level), onsets
           (anomalous units starting in the window)

Units: HDFS = block (session id), OpenStack = VM (instance id), BGL = node x 10-min window (no session id exists,
so the generic fallback is entity x time window).
Train/test: HDFS = config split (train vs validation+test); BGL = first 60% of the time span vs the rest;
OpenStack = the two normal files (reference) vs the abnormal file.
Labels are used only to score tests and to pick "normal" training units for the novelty test.
"""
from __future__ import annotations

import math

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config as cfgmod

W = 600  # window seconds
SEV_SQL = """CASE upper({c}) WHEN 'WARN' THEN 1 WHEN 'WARNING' THEN 1 WHEN 'ERROR' THEN 2 WHEN 'SEVERE' THEN 2
             WHEN 'FATAL' THEN 3 WHEN 'FAILURE' THEN 3 WHEN 'CRITICAL' THEN 3 ELSE 0 END"""


def _sev(col):
    return SEV_SQL.format(c=col)


# ------------------------------------------------------------------ builders
def build_hdfs(cfg=None):
    cfg = cfg or cfgmod.load()
    d = cfg.contract_dir("hdfs_v1")
    ev, bs, lb = d / "events.parquet", d / "block_sessions.parquet", cfg.labels_path("hdfs_v1")
    con = duckdb.connect()
    cut = cfg.train_end
    con.execute(f"""CREATE TABLE lines AS SELECT ts, template_id AS tpl, {_sev('severity_raw')} AS sev, unnest(block_ids) AS unit
                    FROM read_parquet('{ev}')""")
    units = con.execute(f"""
        WITH f AS (SELECT tpl, count(*) AS n FROM lines WHERE ts < {cut} GROUP BY tpl),
             tot AS (SELECT sum(n) AS N, count(*) AS V FROM f),
             s AS (SELECT f.tpl, -log10((f.n + 1.0) / (tot.N + tot.V)) AS surprise FROM f, tot),
             smax AS (SELECT -log10(1.0 / (tot.N + tot.V)) AS unseen FROM tot),
             u AS (SELECT l.unit, max(l.sev) AS max_sev, string_agg(DISTINCT l.tpl, ' ' ORDER BY l.tpl) AS tset,
                          max(coalesce(s.surprise, smax.unseen)) AS surprise, bool_or(s.tpl IS NULL) AS has_unseen, count(*) AS n_lines
                   FROM lines l LEFT JOIN s USING (tpl), smax GROUP BY l.unit)
        SELECT u.*, b.alloc_ts AS start, b.last_ts AS "end", b.replica_nodes AS entities, lab.label,
               CASE WHEN b.alloc_ts < {cut} THEN 'train' ELSE 'test' END AS split
        FROM u JOIN read_parquet('{bs}') b ON b.block_id = u.unit JOIN read_parquet('{lb}') lab ON lab.block_id = u.unit
        ORDER BY u.unit""").df()
    win = con.execute(f"""SELECT (ts // {W}) * {W} AS w, count(*) AS n_lines,
                                 count(*) FILTER (WHERE {_sev('severity_raw')} IN (1, 2)) AS n_warn
                          FROM read_parquet('{ev}') GROUP BY 1""").df()
    uc = con.execute("SELECT unit, tpl, count(*) AS n FROM lines GROUP BY 1, 2").df()
    return _finish("HDFS_v1", "block", units, win, entity_kind="DataNode (from NameNode confirmations)", uc=uc)


def build_bgl(cfg=None, path="data/processed/BGL.parquet"):
    cfg = cfg or cfgmod.load()
    p = cfgmod.ROOT / path
    con = duckdb.connect()
    lo, hi = con.execute(f"SELECT min(ts_unix), max(ts_unix) FROM read_parquet('{p}')").fetchall()[0]
    cut = int(lo + 0.6 * (hi - lo))
    con.execute(f"""CREATE TABLE lines AS SELECT ts_unix AS ts, template_id AS tpl, {_sev('level')} AS sev, node,
                    is_alert, node || '@' || CAST((ts_unix // {W}) * {W} AS VARCHAR) AS unit, (ts_unix // {W}) * {W} AS w
                    FROM read_parquet('{p}')""")
    units = con.execute(f"""
        WITH f AS (SELECT tpl, count(*) AS n FROM lines WHERE ts < {cut} GROUP BY tpl),
             tot AS (SELECT sum(n) AS N, count(*) AS V FROM f),
             s AS (SELECT f.tpl, -log10((f.n + 1.0) / (tot.N + tot.V)) AS surprise FROM f, tot),
             smax AS (SELECT -log10(1.0 / (tot.N + tot.V)) AS unseen FROM tot)
        SELECT l.unit, any_value(l.node) AS node, min(l.w) AS start, min(l.w) + {W} AS "end", bool_or(l.is_alert)::INT AS label,
               max(l.sev) AS max_sev, string_agg(DISTINCT l.tpl, ' ' ORDER BY l.tpl) AS tset,
               max(coalesce(s.surprise, smax.unseen)) AS surprise, bool_or(s.tpl IS NULL) AS has_unseen, count(*) AS n_lines,
               CASE WHEN min(l.w) < {cut} THEN 'train' ELSE 'test' END AS split
        FROM lines l LEFT JOIN s USING (tpl), smax GROUP BY l.unit ORDER BY l.unit""").df()
    units["entities"] = units["node"].map(lambda n: [n])
    win = con.execute(f"""SELECT w, count(*) AS n_lines, count(*) FILTER (WHERE sev IN (1, 2)) AS n_warn FROM lines GROUP BY 1""").df()
    uc = con.execute("SELECT unit, tpl, count(*) AS n FROM lines GROUP BY 1, 2").df()
    return _finish("BGL", "node x 10-min window", units.drop(columns="node"), win, entity_kind="node (rack-midplane-card-chip)", uc=uc)


def build_openstack(cfg=None, path="data/processed/OpenStack.parquet"):
    p = cfgmod.ROOT / path
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE lines AS SELECT epoch(ts)::BIGINT AS ts, template_id AS tpl, {_sev('level')} AS sev, instance_id AS unit,
                    split AS file, is_anomalous_instance FROM read_parquet('{p}')""")
    units = con.execute("""
        WITH f AS (SELECT tpl, count(*) AS n FROM lines WHERE file <> 'abnormal' GROUP BY tpl),
             tot AS (SELECT sum(n) AS N, count(*) AS V FROM f),
             s AS (SELECT f.tpl, -log10((f.n + 1.0) / (tot.N + tot.V)) AS surprise FROM f, tot),
             smax AS (SELECT -log10(1.0 / (tot.N + tot.V)) AS unseen FROM tot)
        SELECT l.unit, min(l.ts) AS start, max(l.ts) AS "end", bool_or(l.is_anomalous_instance)::INT AS label, max(l.sev) AS max_sev,
               string_agg(DISTINCT l.tpl, ' ' ORDER BY l.tpl) AS tset, max(coalesce(s.surprise, smax.unseen)) AS surprise,
               bool_or(s.tpl IS NULL) AS has_unseen, count(*) AS n_lines,
               CASE WHEN bool_or(l.file = 'abnormal') THEN 'test' ELSE 'train' END AS split
        FROM lines l LEFT JOIN s USING (tpl), smax WHERE l.unit IS NOT NULL GROUP BY l.unit ORDER BY l.unit""").df()
    units["entities"] = [[] for _ in range(len(units))]   # one compute host: no entity dimension
    win = con.execute(f"""SELECT (ts // {W}) * {W} AS w, count(*) AS n_lines, count(*) FILTER (WHERE sev IN (1, 2)) AS n_warn
                          FROM lines GROUP BY 1""").df()
    uc = con.execute("SELECT unit, tpl, count(*) AS n FROM lines WHERE unit IS NOT NULL GROUP BY 1, 2").df()
    return _finish("OpenStack", "VM (instance)", units, win, entity_kind="none (single compute host)", uc=uc)


def _finish(name, unit_kind, units, win, entity_kind, uc=None):
    units["label"] = units["label"].astype(int)
    units["duration_s"] = (units["end"] - units["start"]).astype(float)
    on = units[units.label == 1].groupby((units.start // W) * W).size()
    win = win.set_index("w").sort_index()
    full = pd.RangeIndex(int(win.index.min()), int(win.index.max()) + W, W)
    win = win.reindex(full, fill_value=0)
    win["onsets"] = on.reindex(win.index, fill_value=0)
    win["units_started"] = units.groupby((units.start // W) * W).size().reindex(win.index, fill_value=0)
    win["anomaly_rate"] = (win.onsets / win.units_started.where(win.units_started > 0)).fillna(0.0)
    win["active"] = win.n_lines > 0
    return {"name": name, "unit_kind": unit_kind, "entity_kind": entity_kind, "units": units, "windows": win, "unit_counts": uc}


# ------------------------------------------------------------------ tests
def _pr(flag, y):
    tp = int((flag & y).sum()); fp = int((flag & ~y).sum()); fn = int((~flag & y).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return round(p, 3), round(r, 3)


def _auc(score, y):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return round(float(roc_auc_score(y, score)), 3)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return float("nan")
    n = len(x)
    return round(float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())), 3)


def run_tests(ds) -> dict:
    u, w = ds["units"], ds["windows"]
    y = u.label.values.astype(bool)
    te = (u.split == "test").values
    tr = ~te
    out = {"dataset": ds["name"], "unit": ds["unit_kind"], "entity": ds["entity_kind"],
           "units": len(u), "anomalous_units": int(y.sum()), "anomaly_rate_%": round(100 * y.mean(), 2),
           "test_units": int(te.sum()), "test_anomalous": int(y[te].sum())}
    # T1 severity
    top = int(u.max_sev.max())
    for k, nm in [(1, "warn+"), (2, "error+"), (3, "fatal/critical")]:
        p, r = _pr(u.max_sev.values >= k, y)
        out[f"T1 unit has {nm} line: precision"] = p
        out[f"T1 unit has {nm} line: recall"] = r
    out["T1 share of anomalous units with no line above INFO %"] = round(100 * (u.max_sev[y] == 0).mean(), 1)
    # T2 rare template (unsupervised)
    out["T2 rarest-template surprise AUC (test)"] = _auc(u.surprise[te], y[te])
    # T3 unseen templates
    out["T3 anomalous test units with a template unseen in train %"] = round(100 * u.has_unseen[te & y].mean(), 1) if (te & y).any() else float("nan")
    out["T3 normal test units with a template unseen in train %"] = round(100 * u.has_unseen[te & ~y].mean(), 2)
    # T4 template-set novelty vs train-normal units
    known = set(u.tset[tr & ~y])
    nov = ~u.tset.isin(known).values
    p, r = _pr(nov[te], y[te])
    out["T4 template-set novelty (test): precision"] = p
    out["T4 template-set novelty (test): recall"] = r
    out["T4 distinct normal template sets in train"] = len(known)
    # T5 duration deviation (only where units have a natural duration)
    if ds["unit_kind"].startswith("node x"):
        out["T5 duration-deviation AUC (test)"] = float("nan")
    else:
        ld = np.log1p(u.duration_s.clip(lower=0))
        med = np.median(ld[tr & ~y])
        out["T5 duration-deviation AUC (test)"] = _auc(np.abs(ld[te] - med), y[te])
    # T6-T9 need enough anomalous windows to mean anything
    a = w[w.active]
    enough = int((a.onsets > 0).sum()) >= 5
    out["anomalous 10-min windows"] = int((a.onsets > 0).sum())
    if not enough:
        for kname in ["T6 dispersion of anomaly onsets per 10 min (var/mean; 1 = random)", "T6 share of onsets in the busiest 1% of windows (by onsets) %",
                      "T7 P(anomaly window | top-5% volume) / base rate", "T7 spearman(volume, onsets)", "T7 spearman(volume, anomaly rate)",
                      "T7 anomaly rate in top-1% volume windows / median-window rate", "T8 cluster persistence: P(next | now) / P(next | not now)",
                      "T9 AUC next-window anomaly from warn/error count now", "T9 AUC next-window anomaly from anomaly count now (persistence)",
                      "T9 AUC from warn/error count, quiet windows only"]:
            out[kname] = float("nan")
        return _entity_and_drift(out, u, y, tr, te)
    # T6 temporal clustering (windows with any log activity)
    on = a.onsets
    out["T6 dispersion of anomaly onsets per 10 min (var/mean; 1 = random)"] = round(float(on.var() / on.mean()), 1) if on.mean() > 0 else float("nan")
    k = max(1, int(math.ceil(0.01 * len(a))))
    out["T6 share of onsets in the busiest 1% of windows (by onsets) %"] = round(100 * on.sort_values(ascending=False).head(k).sum() / on.sum(), 1)
    # T7 volume vs anomaly
    hasan = (a.onsets > 0)
    top5 = a.n_lines >= a.n_lines.quantile(0.95)
    out["T7 P(anomaly window | top-5% volume) / base rate"] = round(float(hasan[top5].mean() / hasan.mean()), 2) if hasan.mean() > 0 else float("nan")
    out["T7 spearman(volume, onsets)"] = round(float(a.n_lines.corr(a.onsets, method="spearman")), 3)
    b_ = a[a.units_started > 0]
    out["T7 spearman(volume, anomaly rate)"] = round(float(b_.n_lines.corr(b_.anomaly_rate, method="spearman")), 3)
    t1 = b_.n_lines >= b_.n_lines.quantile(0.99)
    med_rate = b_.anomaly_rate.median()
    out["T7 anomaly rate in top-1% volume windows / median-window rate"] = round(float(b_.anomaly_rate[t1].mean() / med_rate), 2) if med_rate > 0 else float("nan")
    # T8 persistence and T9 warning precursor (cluster level, consecutive windows)
    nxt = (w.onsets.shift(-1) > 0)
    cur = (w.onsets > 0)
    m = w.active & w.active.shift(-1, fill_value=False)
    p1 = nxt[m & cur].mean(); p0 = nxt[m & ~cur].mean()
    out["T8 cluster persistence: P(next | now) / P(next | not now)"] = round(float(p1 / p0), 1) if p0 > 0 else float("inf")
    out["T9 AUC next-window anomaly from warn/error count now"] = _auc(w.n_warn[m], nxt[m])
    out["T9 AUC next-window anomaly from anomaly count now (persistence)"] = _auc(w.onsets[m], nxt[m])
    q = m & ~cur
    out["T9 AUC from warn/error count, quiet windows only"] = _auc(w.n_warn[q], nxt[q])
    return _entity_and_drift(out, u, y, tr, te)


def _entity_and_drift(out, u, y, tr, te):
    # T10 entity concentration and entity persistence ("hot" = at least half of the entity's units in the window anomalous)
    names = ["T10 entities", "T10 gini of anomalies over entities", "T10 share of anomalous units touching the top 1% entities %",
             "T10 hot entity-window persistence: P(hot next | hot now)", "T10 hot entity-window persistence: P(hot next | not hot now)"]
    if any(len(e) for e in u.entities):
        ex = u[["entities", "label", "start"]].explode("entities").dropna()
        per = ex.groupby("entities").label.agg(["sum", "size"])
        out[names[0]] = len(per)
        out[names[1]] = gini(per["sum"])
        k = max(1, int(math.ceil(0.01 * len(per))))
        topk = set(per["sum"].sort_values(ascending=False).head(k).index)
        out[names[2]] = round(100 * u.entities[y].map(lambda e: bool(set(e) & topk)).mean(), 1)
        ew = ex.assign(w=(ex.start // W) * W).groupby(["entities", "w"]).label.agg(["mean", "size"]).reset_index().sort_values(["entities", "w"])
        multi = ew["size"].max() > 1
        ew = ew[ew["size"] >= (10 if multi else 1)]
        ew["hot"] = ew["mean"] >= 0.5
        ew["next_hot"] = ew.groupby("entities").hot.shift(-1)
        ew["gap"] = ew.groupby("entities").w.shift(-1) - ew.w
        v = ew[ew.gap == W]
        out[names[3]] = round(float(v.next_hot[v.hot].mean()), 3)
        out[names[4]] = round(float(v.next_hot[~v.hot].mean()), 4)
    else:
        for kname in names:
            out[kname] = float("nan")
    # T11 drift
    out["T11 anomaly rate train %"] = round(100 * y[tr].mean(), 2)
    out["T11 anomaly rate test %"] = round(100 * y[te].mean(), 2)
    return out


def run_all(cfg=None) -> pd.DataFrame:
    cfg = cfg or cfgmod.load()
    res = [run_tests(b(cfg)) for b in (build_hdfs, build_bgl, build_openstack)]
    return pd.DataFrame(res).set_index("dataset").T


# ------------------------------------------------------------------ T12: one generic supervised recipe, per dataset
FAMILIES = ["counts", "rarity", "timing", "severity", "entity_history"]


def generic_features(ds, max_vocab=200):
    """Dataset-agnostic feature families for every unit. Vocabulary and entity history come from TRAIN units only."""
    u, uc = ds["units"].reset_index(drop=True), ds["unit_counts"]
    tr = (u.split == "train").values
    idx = pd.Series(np.arange(len(u)), index=u.unit)
    vc = uc[uc.unit.isin(set(u.unit[tr]))].groupby("tpl").n.sum().sort_values(ascending=False)
    vocab = list(vc.index[:max_vocab])
    col = pd.Series(np.arange(len(vocab)), index=vocab)
    X_counts = np.zeros((len(u), len(vocab) + 1), dtype=np.float32)        # last column: all other templates
    r = idx.reindex(uc.unit).values
    c = col.reindex(uc.tpl).fillna(len(vocab)).astype(int).values
    np.add.at(X_counts, (r, c), uc.n.values.astype(np.float32))
    fam = {"counts": (np.log1p(X_counts), [f"cnt:{t}" for t in vocab] + ["cnt:other"]),
           "rarity": (np.c_[u.surprise.values, u.has_unseen.values.astype(float)].astype(np.float32), ["surprise", "has_unseen"]),
           "timing": (np.c_[np.log1p(u.duration_s.clip(lower=0).values), np.log1p(u.n_lines.values)].astype(np.float32), ["log_duration", "log_n_lines"]),
           "severity": (u.max_sev.values.astype(np.float32)[:, None], ["max_sev"])}
    if any(len(e) for e in u.entities):
        ex = u.loc[tr, ["entities", "label"]].explode("entities").dropna()
        rate = ex.groupby("entities").label.mean()
        base = float(u.label[tr].mean())
        eh = u.entities.map(lambda es: max([rate.get(e, base) for e in es], default=base)).values.astype(np.float32)
    else:
        eh = np.zeros(len(u), dtype=np.float32)
    fam["entity_history"] = (eh[:, None], ["entity_train_anomaly_rate"])
    return u, fam


def supervised_recipe(ds, families=None, max_train_normals=400_000, seed=0):
    """Train HistGradientBoosting on the train period of ONE dataset, score its test period.
    Returns PR-AUC (average precision), ROC-AUC and R-precision (precision at k = number of test anomalies)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    u, fam = ds["_feat"] if "_feat" in ds else generic_features(ds)
    ds["_feat"] = (u, fam)
    families = families or FAMILIES
    X = np.hstack([fam[f][0] for f in families])
    y = u.label.values.astype(int)
    tr, te = (u.split == "train").values, (u.split == "test").values
    if y[tr].sum() < 10 or y[te].sum() < 10:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "r_precision": float("nan"),
                "note": f"too few labelled anomalies (train {int(y[tr].sum())}, test {int(y[te].sum())})"}
    rng = np.random.default_rng(seed)
    tri = np.where(tr)[0]
    neg, pos = tri[y[tri] == 0], tri[y[tri] == 1]
    if len(neg) > max_train_normals:
        neg = rng.choice(neg, max_train_normals, replace=False)
    sel = np.sort(np.r_[neg, pos])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    clf.fit(X[sel], y[sel])
    p = clf.predict_proba(X[te])[:, 1]
    yt = y[te]
    k = int(yt.sum())
    top = np.argsort(-p, kind="stable")[:k]
    return {"pr_auc": round(float(average_precision_score(yt, p)), 3), "roc_auc": _auc(p, yt),
            "r_precision": round(float(yt[top].mean()), 3), "test_base_rate": round(float(yt.mean()), 4)}


def family_ablation(ds) -> pd.DataFrame:
    rows = {"all families": supervised_recipe(ds)}
    for f in FAMILIES:
        rows[f"without {f}"] = supervised_recipe(ds, [g for g in FAMILIES if g != f])
    for f in FAMILIES:
        rows[f"{f} only"] = supervised_recipe(ds, [f])
    return pd.DataFrame(rows).T
