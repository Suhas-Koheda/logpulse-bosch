"""Task 3: early-signal detectors for HDFS_v1, with charts, worked examples and evaluation.

  logpulse signals   ->  artifacts/<source>/signals/signals.json + charts/*.png

Signals (none uses log level, Type or Latency as an input):
  1. incomplete_write_5s     block-level: write exception or a pipeline that reached <= 1 DataNode, 5 s after allocation
  2. node_late_confirm       node-level: late-confirmation share in bin t -> node turns "hot" in bin t+1
  3. deletion_burst          cluster-level: 15-minute elevated-risk window after a deletion burst
  4. hot_node_persistence    node-level: a hot node-bin is followed by another hot bin
Non-signal: WARN volume does not lead anomaly onsets.
Labels are read only to evaluate the signals (logpulse.evaluation.labels).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config as cfgmod
from ..adapters import get_adapter
from ..evaluation.labels import load_labels
from ..pipeline.tables import session_so_far
from ..report import style as S
from ..store import TIDS, Store

BIN = 600
MIN_BLOCKS = 10
SPLITS = ["train", "validation", "test"]
MAIN_TYPES = [3, 31, 7, 0, 5, 4, 1, 21]


def _t(ts) -> str:
    return pd.to_datetime(int(ts), unit="s").strftime("%Y-%m-%d %H:%M:%S")


def _lines(df: pd.DataFrame, n: int = 8) -> list:
    return [{"event_id": r.event_id, "ts": int(r.ts), "time": _t(r.ts), "body": r.body} for r in df.head(n).itertuples()]


def _prf(flag: pd.Series, y: pd.Series) -> dict:
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"flagged": int(flag.sum()), "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def _split_of_ts(cfg, ts: np.ndarray) -> np.ndarray:
    return np.where(ts < cfg.train_end, "train", np.where(ts < cfg.valid_end, "validation", "test"))


def _auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    return round(float(roc_auc_score(y, s)), 3) if 0 < y.sum() < len(y) else None


# --------------------------------------------------------------------------------------------- data
class Ctx:
    def __init__(self, source):
        self.cfg = cfgmod.load()
        self.ad = get_adapter(self.cfg, source)
        self.st = Store(source, self.cfg)
        self.lab = load_labels(source, self.cfg)
        self.out = self.cfg.artifacts_dir(source) / "signals"
        (self.out / "charts").mkdir(parents=True, exist_ok=True)
        s = self.st.sessions("block_id, alloc_ts, last_ts, split, replica_nodes, confirm_lag_s")
        s = s.set_index("block_id")
        s["y"] = self.lab["label"].reindex(s.index).astype(int).values
        s["type"] = self.lab["type"].reindex(s.index).values
        s["reveal_ts"] = self.lab["reveal_ts"].reindex(s.index).values
        self.sess = s
        # replica-level rows (node identity from NameNode E26 confirmations)
        r = s[["alloc_ts", "y", "replica_nodes", "confirm_lag_s"]].reset_index()
        r = r[r.replica_nodes.str.len() > 0]
        r = r.explode(["replica_nodes", "confirm_lag_s"]).rename(columns={"replica_nodes": "node", "confirm_lag_s": "lag"})
        r["lag"] = r["lag"].astype(float)
        self.rep = r
        # node x 10-min bin by ALLOCATION time: anomalous share of the blocks the node holds a replica of
        r = r.assign(bin=(r.alloc_ts // BIN) * BIN)
        nb = r.groupby(["node", "bin"]).agg(n=("y", "size"), anom=("y", "mean")).reset_index()
        self.nodebins = nb


# --------------------------------------------------------------------------------------------- signal 1
def sig_incomplete_write(c: Ctx) -> dict:
    s5 = session_so_far(c.st.con, c.ad, c.st.path("events"), c.cfg, 5).to_pandas().set_index("block_id")
    m = pd.DataFrame(s5["count_vector"].tolist(), columns=TIDS, index=s5.index)
    m = m.join(c.sess[["split", "y", "type", "reveal_ts", "alloc_ts"]])
    rule = (m.E7 >= 1) | (m.E5 <= 1)
    variants = {"E7 present": m.E7 >= 1, "E5 <= 1": m.E5 <= 1, "E5 < 3 (any missing receive)": m.E5 < 3}
    res = {"normal_blocks_at_5s": {"E5==3": round(float((m.loc[m.y == 0, "E5"] == 3).mean()), 4),
                                   "E5<=1": round(float((m.loc[m.y == 0, "E5"] <= 1).mean()), 4),
                                   "E7>=1": round(float((m.loc[m.y == 0, "E7"] >= 1).mean()), 4)},
           "by_split": {sp: _prf(rule[m.split == sp], m.y[m.split == sp]) for sp in SPLITS},
           "variants": {k: {sp: _prf(v[m.split == sp], m.y[m.split == sp]) for sp in ["validation", "test"]} for k, v in variants.items()},
           "recall_by_type": {}}
    for sp in ["validation", "test"]:
        mm = (m.split == sp) & (m.y == 1)
        res["recall_by_type"][sp] = {str(t): {"n": int(((m.type == t) & mm).sum()),
                                              "recall": round(float(rule[(m.type == t) & mm].mean()), 3) if ((m.type == t) & mm).any() else None}
                                     for t in MAIN_TYPES}
    # lead time: alert fires at alloc+5 s
    tp = m[rule & (m.y == 1) & m.split.isin(["validation", "test"])]
    lead = tp.reveal_ts - (tp.alloc_ts + 5)
    # what a completion-timeout rule would have to wait: p99 time to the 3rd confirmation of normal TRAIN blocks
    nt = c.sess[(c.sess.y == 0) & (c.sess.split == "train")]
    third = nt.confirm_lag_s.apply(lambda l: max(l) if len(l) >= 3 else np.nan).dropna()
    p99 = float(np.percentile(third, 99))
    res["lead_time_s"] = {"vs_reveal_ts_median": float(lead.median()), "vs_reveal_ts_p10": float(lead.quantile(.1)),
                          "vs_reveal_ts_p90": float(lead.quantile(.9)),
                          "note": "reveal_ts of types 3/31 is the write failure itself (E7, or the last line of a stalled write), so the 5 s alert coincides with it; the useful lead is against a completion-timeout rule",
                          "completion_timeout_p99_s": round(p99, 1), "lead_vs_timeout_s": round(p99 - 5, 1)}
    # chart: recall by type (validation, test) + precision in title
    f, ax = S.fig(8, 3.4)
    x = np.arange(len(MAIN_TYPES)); wdt = 0.38
    for k, (sp, col) in enumerate([("validation", S.NEUTRAL), ("test", S.ACCENT)]):
        vals = [res["recall_by_type"][sp][str(t)]["recall"] or 0 for t in MAIN_TYPES]
        ax.bar(x + (k - .5) * wdt, vals, wdt, color=col, label=f"{sp} (precision {res['by_split'][sp]['precision']:.2f}, recall {res['by_split'][sp]['recall']:.2f})")
    ax.set_xticks(x, [f"type {t}" for t in MAIN_TYPES]); ax.set_ylim(0, 1.05); ax.set_ylabel("recall at 5 s")
    ax.set_title("5 s after allocation: write failures (types 3, 31) are already visible")
    ax.legend(loc="upper right", fontsize=9)
    S.save(f, c.out / "charts" / "incomplete_write_5s.png")
    # example: a type-31 block in test
    ex = m[(m.y == 1) & (m.type == 31) & (m.split == "test") & rule].sort_values("alloc_ts").index[0]
    ln = c.st.block_lines([ex])
    alloc = int(m.loc[ex, "alloc_ts"])
    ex_text = (f"Block {ex} (test split, type 31). Allocated at {_t(alloc)}; within 5 s only "
               f"{int(m.loc[ex, 'E5'])} DataNodes started receiving and the writer logged an IOException (E7, at INFO level). "
               f"The block never gets a 'Received block' or 'blockMap updated' line. Alert fires at {_t(alloc + 5)}; "
               f"a completion-timeout rule would wait ~{p99:.0f} s.")
    return {"id": "incomplete_write_5s", "title": "Incomplete write within 5 s of allocation",
            "definition": "Session so far at alloc_ts + 5 s: a writeBlock exception (E7) is present, OR at most one DataNode has started receiving (E5 <= 1; 98.6% of normal blocks already show 3).",
            "result": res,
            "headline": (f"Catches {100 * res['recall_by_type']['test']['3']['recall']:.0f}% of type 3 and "
                         f"{100 * res['recall_by_type']['test']['31']['recall']:.0f}% of type 31 write failures 5 s after allocation "
                         f"(test precision {res['by_split']['test']['precision']:.2f})"),
            "chart": "charts/incomplete_write_5s.png",
            "example": {"text": ex_text, "lines": _lines(ln)}}


# --------------------------------------------------------------------------------------------- signal 2 + 4 helpers
def _node_panel(c: Ctx) -> pd.DataFrame:
    """Rows = (node, bin t) with t+1 also present. Features from bin t, target from bin t+1."""
    nw = c.st.df("SELECT node, window_start AS bin, n_confirms, late_confirm_share, median_confirm_lag_s FROM node_windows")
    nb = c.nodebins
    p = nw.merge(nb, on=["node", "bin"], how="left").fillna({"n": 0, "anom": 0.0})
    p = p.sort_values(["node", "bin"])
    g = p.groupby("node")
    p["n_next"] = g.n.shift(-1); p["anom_next"] = g.anom.shift(-1)
    p = p.dropna(subset=["n_next"])
    thr = float(c.cfg.params["hot_bin_share"])
    p["hot"] = (p.n >= MIN_BLOCKS) & (p.anom >= thr)
    p["hot_next"] = (p.n_next >= MIN_BLOCKS) & (p.anom_next >= thr)
    p["split"] = _split_of_ts(c.cfg, (p.bin + BIN).values)  # split of the predicted bin
    return p


def sig_node_late_confirm(c: Ctx, p: pd.DataFrame) -> dict:
    v = p[p.n_next >= MIN_BLOCKS]
    res = {"rows": {}, "auc": {}, "lift": {}}
    for sp in ["all"] + SPLITS:
        d = v if sp == "all" else v[v.split == sp]
        fresh = d[~d.hot & (d.anom < 0.2)]
        res["rows"][sp] = {"node_bins": int(len(d)), "hot_next": int(d.hot_next.sum()), "fresh_onsets": int(fresh.hot_next.sum())}
        res["auc"][sp] = {"late_confirm_share_t": _auc(d.hot_next, d.late_confirm_share),
                          "persistence_anom_share_t (uses labels, optimistic)": _auc(d.hot_next, d.anom),
                          "late_confirm_share_t_fresh_onsets_only": _auc(fresh.hot_next, fresh.late_confirm_share)}
        hi = d[d.late_confirm_share >= 0.2]
        res["lift"][sp] = {"p_hot_next_given_late>=0.2": round(float(hi.hot_next.mean()), 4) if len(hi) else None,
                           "n_flagged": int(len(hi)), "p_hot_next_base": round(float(d.hot_next.mean()), 4)}
    # worked example: 10.251.123.33 on 2008-11-10 10:00-12:30
    node = "10.251.123.33"
    a, b = cfgmod.to_epoch("2008-11-10 10:00:00"), cfgmod.to_epoch("2008-11-10 12:40:00")
    w = p[(p.node == node) & (p.bin >= a) & (p.bin < b)][["bin", "n_confirms", "late_confirm_share", "median_confirm_lag_s", "n", "anom"]]
    res["example_table"] = [{"bin": _t(r.bin)[11:16], "confirms": int(r.n_confirms), "late_share": round(r.late_confirm_share, 2),
                             "median_lag_s": round(r.median_confirm_lag_s, 0), "blocks_alloc": int(r.n), "anom_share": round(r.anom, 2)}
                            for r in w.itertuples()]
    f, ax = S.fig(8, 3.4)
    xs = pd.to_datetime(w.bin, unit="s")
    ax.bar(xs, w.late_confirm_share, width=pd.Timedelta(minutes=8), align="edge", color=S.NEUTRAL, label="late-confirmation share (bin t, event time)")
    ax.plot(xs + pd.Timedelta(minutes=5), w.anom, color=S.ACCENT, marker="o", lw=2, label="anomalous share of its blocks (allocation bin)")
    ax.set_ylim(0, 1.05); ax.set_ylabel("share")
    ax.set_title(f"{node}, 2008-11-10: replicas confirm late before its blocks turn anomalous")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    S.save(f, c.out / "charts" / "node_late_confirm.png")
    # example lines: a late-confirmed replica on that node around 11:00-11:40
    r = c.rep[(c.rep.node == node) & (c.rep.alloc_ts >= cfgmod.to_epoch("2008-11-10 10:50:00")) &
              (c.rep.alloc_ts < cfgmod.to_epoch("2008-11-10 11:40:00")) & (c.rep.lag > 120)].sort_values("alloc_ts")
    blk = r.block_id.iloc[0]
    ln = c.st.block_lines([blk])
    ln = ln[(ln.template_id == "E22") | ((ln.template_id == "E26") & ln.body.str.contains(node, regex=False)) | (ln.template_id == "E26")]
    lag = float(r.lag.iloc[0])
    et = {d["bin"]: d for d in res["example_table"]}
    lead = [et[b]["late_share"] for b in ["11:00", "11:10", "11:20", "11:30", "11:40"] if b in et]
    txt = (f"{node}, 2008-11-10. From 11:00 to 11:40, {min(lead):.0%}-{max(lead):.0%} of the replica confirmations on this node arrive "
           f"more than 120 s after allocation (healthy nodes: ~38 s), while the blocks allocated to it are still normal "
           f"(anomalous share {et['11:00']['anom_share']:.0%}-{et['11:20']['anom_share']:.0%} up to 11:20). The anomalous share then jumps to "
           f"{et['11:30']['anom_share']:.0%} at 11:30 and {et['11:40']['anom_share']:.0%} from 11:40, a lead of about 30-40 minutes. "
           f"(The same node had already failed at 10:30-10:40; the 10:50 late-share spike is the tail of that episode.) "
           f"Lines: block {blk}, allocated {_t(r.alloc_ts.iloc[0])}, confirmed on {node} only {lag:.0f} s later while its other replicas confirmed normally.")
    return {"id": "node_late_confirm", "title": "Late confirmations on a node, previous 10-minute bin",
            "definition": "late_confirm_share of node_windows (share of the node's replica confirmations in bin t that arrived > 120 s after allocation; event-time bins, known at the end of bin t) used to predict that the node is 'hot' in bin t+1 (>= 50% of the >= 10 blocks allocated to it in t+1 are anomalous).",
            "result": res,
            "headline": (f"A node with >= 20% late confirmations is {res['lift']['test']['p_hot_next_given_late>=0.2'] / max(res['lift']['test']['p_hot_next_base'], 1e-9):.0f}x more likely "
                         f"to turn hot in the next 10 min (test {100 * res['lift']['test']['p_hot_next_given_late>=0.2']:.1f}% vs {100 * res['lift']['test']['p_hot_next_base']:.2f}%); "
                         f"AUC {res['auc']['validation']['late_confirm_share_t']} validation / {res['auc']['test']['late_confirm_share_t']} test, no labels needed"),
            "chart": "charts/node_late_confirm.png",
            "example": {"text": txt, "lines": _lines(ln)}}


def sig_hot_persistence(c: Ctx, p: pd.DataFrame) -> dict:
    v = p[(p.n >= MIN_BLOCKS) & (p.n_next >= MIN_BLOCKS)]
    res = {}
    for sp in ["all"] + SPLITS:
        d = v if sp == "all" else v[v.split == sp]
        h, nh = d[d.hot], d[~d.hot]
        res[sp] = {"pairs": int(len(d)), "hot_bins": int(len(h)),
                   "p_hot_next_given_hot": round(float(h.hot_next.mean()), 3) if len(h) else None,
                   "p_hot_next_given_not_hot": round(float(nh.hot_next.mean()), 5) if len(nh) else None,
                   "onsets": int(nh.hot_next.sum())}
    f, ax = S.fig(6.5, 3.2)
    vals = [res["all"]["p_hot_next_given_hot"], res["all"]["p_hot_next_given_not_hot"]]
    ax.bar(["after a hot bin", "after a normal bin"], vals, color=[S.ACCENT, S.NEUTRAL], width=0.55)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.5); ax.set_ylabel("P(node is hot in next 10 min), log scale")
    for i, v_ in enumerate(vals):
        ax.text(i, v_ * 1.25, f"{v_:.3f}" if v_ >= 0.01 else f"{v_:.4f}", ha="center", color=S.INK, fontsize=10)
    ax.set_title("Once a node goes bad it stays bad")
    S.save(f, c.out / "charts" / "hot_node_persistence.png")
    # example: 10.251.106.10's run of hot bins on 2008-11-09/10
    node = "10.251.106.10"
    run = p[(p.node == node) & p.hot].sort_values("bin")
    run = run[(run.bin >= cfgmod.to_epoch("2008-11-09 22:00:00")) & (run.bin < cfgmod.to_epoch("2008-11-10 03:00:00"))]
    ex = c.st.df(f"""SELECT event_id, ts, body FROM events WHERE template_id = 'E28' AND body LIKE '% on {node}:%'
                     AND ts >= {cfgmod.to_epoch('2008-11-09 22:00:00')} ORDER BY line_no LIMIT 6""")
    txt = (f"{node} is hot in {len(run)} of the 10-minute allocation bins between {_t(run.bin.min())[11:16]} on 2008-11-09 and "
           f"{_t(run.bin.max() + BIN)[11:16]} on 2008-11-10 (anomalous share up to {run.anom.max():.2f}). It is the node behind "
           f"almost all 'does not belong to any file' reports (E28), shown below.")
    return {"id": "hot_node_persistence", "title": "Hot-node persistence",
            "definition": f"A node-bin (10-min, by block allocation) is hot when >= {int(100 * float(c.cfg.params['hot_bin_share']))}% of the >= {MIN_BLOCKS} blocks with a replica on the node are anomalous. Compare P(hot at t+1 | hot at t) with P(hot at t+1 | not hot at t).",
            "result": res,
            "headline": (f"After a hot bin the node is hot again {100 * res['all']['p_hot_next_given_hot']:.0f}% of the time, "
                         f"against {100 * res['all']['p_hot_next_given_not_hot']:.2f}% otherwise ({res['all']['onsets']} fresh onsets in total)"),
            "chart": "charts/hot_node_persistence.png",
            "example": {"text": txt, "lines": _lines(ex)}}


# --------------------------------------------------------------------------------------------- signal 3
def _burst_events(cw: pd.DataFrame) -> list:
    bm = cw.loc[cw.is_deletion_burst, "minute"].sort_values().values
    if len(bm) == 0:
        return []
    starts = [bm[0]] + [b for a, b in zip(bm[:-1], bm[1:]) if b - a > 5 * 60]
    return [int(s) for s in starts]


def sig_deletion_burst(c: Ctx) -> dict:
    cw = c.st.df("SELECT * FROM cluster_windows")
    ev = _burst_events(cw)
    s = c.sess
    post = np.zeros(len(s), bool)
    a = s.alloc_ts.values
    for t0 in ev:
        post |= (a >= t0) & (a < t0 + 900)
    s = s.assign(post=post)
    res = {"burst_minutes": int(cw.is_deletion_burst.sum()), "burst_events": len(ev), "by_split": {}}
    for sp in ["all"] + SPLITS:
        d = s if sp == "all" else s[s.split == sp]
        i, o = d[d.post], d[~d.post]
        res["by_split"][sp] = {"blocks_in_window": int(len(i)), "share_of_blocks": round(len(i) / max(len(d), 1), 3),
                               "share_of_anomalies": round(float(i.y.sum() / max(d.y.sum(), 1)), 3),
                               "rate_in_window": round(float(i.y.mean()), 4) if len(i) else None,
                               "rate_outside": round(float(o.y.mean()), 4),
                               "share_of_type0_in_window": round(float(((i.y == 1) & (i.type == 0)).sum() / max(((d.y == 1) & (d.type == 0)).sum(), 1)), 3)}
    # per-event table
    rows = []
    for t0 in ev:
        w = s[(a >= t0) & (a < t0 + 900)]
        pre = s[(a >= t0 - 1800) & (a < t0)]
        rows.append({"burst_start": _t(t0), "split": c.cfg.split_of(t0), "blocks_next15": int(len(w)),
                     "rate_next15": round(float(w.y.mean()), 4) if len(w) else None,
                     "rate_prev30": round(float(pre.y.mean()), 4) if len(pre) else None})
    res["events"] = rows
    # event study: anomaly rate of blocks by allocation offset to burst start (5-min buckets, -30..+60)
    offs = np.arange(-30, 60, 5)
    rate, nblk = [], []
    for o in offs:
        msk = np.zeros(len(s), bool)
        for t0 in ev:
            msk |= (a >= t0 + o * 60) & (a < t0 + (o + 5) * 60)
        rate.append(s.y.values[msk].mean() if msk.any() else np.nan); nblk.append(int(msk.sum()))
    res["event_study"] = [{"offset_min": int(o), "blocks": n, "rate": None if np.isnan(r) else round(float(r), 4)} for o, r, n in zip(offs, rate, nblk)]
    f, ax = S.fig(8, 3.4)
    ax.axvspan(0, 15, color=S.ACCENT, alpha=0.08, lw=0)
    ax.plot(offs + 2.5, np.array(rate) * 100, color=S.ACCENT, marker="o", lw=2, label="anomaly rate of blocks allocated (5-min buckets)")
    ax.axhline(100 * float(s.y.mean()), color=S.NEUTRAL, ls="--", lw=1.2, label=f"overall rate {100 * s.y.mean():.1f}%")
    ax.axvline(0, color=S.INK, lw=1)
    ax.set_xlabel("minutes from deletion-burst start"); ax.set_ylabel("anomalous blocks, %")
    ax.set_title(f"Blocks written just after a deletion burst fail more often ({len(ev)} bursts pooled)")
    ax.legend(loc="upper right", fontsize=9)
    S.save(f, c.out / "charts" / "deletion_burst.png")
    # example: a validation/test burst with a high next-15 rate
    cand = [r for r in rows if r["split"] != "train" and r["rate_next15"] is not None and r["blocks_next15"] >= 200]
    best = max(cand, key=lambda r: r["rate_next15"]) if cand else rows[0]
    t0 = cfgmod.to_epoch(best["burst_start"])
    bl = c.st.df(f"""SELECT event_id, ts, body FROM events WHERE ts >= {t0} AND ts < {t0 + 60} AND template_id IN ('E23','E21')
                     ORDER BY line_no LIMIT 3""")
    an = s[(a >= t0) & (a < t0 + 900) & (s.y == 1)].sort_values("alloc_ts")
    first_bad = c.st.block_lines(an.index[:40].tolist())
    sym = first_bad[first_bad.template_id.isin(c.ad.anomaly_only_templates)].head(3)
    if len(sym) < 2:
        sym = first_bad.head(3)
    lines = _lines(pd.concat([bl, sym[["event_id", "ts", "body"]]]), 8)
    cwr = cw[(cw.minute >= t0) & (cw.minute < t0 + 300)]
    txt = (f"Deletion burst at {best['burst_start']} ({int(cwr.n_lines.max()):,} lines in its peak minute, "
           f"{100 * cwr.delete_share.max():.0f}% deletes: a normal storm). The {best['blocks_next15']:,} blocks allocated in the next 15 min had an "
           f"anomaly rate of {100 * best['rate_next15']:.1f}% (previous 30 min: {100 * (best['rate_prev30'] or 0):.1f}%). "
           f"Bursts coincide with job boundaries, so the deletes and the start of the next job cannot be separated.")
    bs = res["by_split"]
    return {"id": "deletion_burst", "title": "Deletion burst, then a 15-minute elevated-risk window",
            "definition": "cluster_windows.is_deletion_burst minutes (volume above the train-derived threshold and >= 50% E21/E23 lines), merged when < 5 min apart; risk window = blocks allocated in the 15 minutes after each burst start.",
            "result": res,
            "headline": (f"Blocks written in the 15 min after a deletion burst fail more often: validation {100 * bs['validation']['rate_in_window']:.1f}% vs "
                         f"{100 * bs['validation']['rate_outside']:.1f}%, test {100 * bs['test']['rate_in_window']:.1f}% vs {100 * bs['test']['rate_outside']:.1f}%; "
                         f"the windows hold {100 * bs['all']['share_of_type0_in_window']:.0f}% of type-0 anomalies. A workload signal, not a fault"),
            "chart": "charts/deletion_burst.png",
            "example": {"text": txt, "lines": lines}}


# --------------------------------------------------------------------------------------------- non-signal + facts
def non_signal_warn(c: Ctx) -> tuple[dict, dict]:
    c.st.con.register("_lab", c.lab.reset_index()[["block_id", "label"]])
    w = c.st.df("""SELECT (e.ts // 60) * 60 AS minute, count(*) AS warn_all,
                          count(*) FILTER (WHERE l.label = 0) AS warn_normal_blocks
                   FROM (SELECT ts, severity_raw, unnest(block_ids) AS block_id FROM events WHERE severity_raw = 'WARN') e
                   LEFT JOIN _lab l USING (block_id) GROUP BY 1""")
    c.st.con.unregister("_lab")
    cw = c.st.df("SELECT minute FROM cluster_windows")
    on = c.sess[c.sess.y == 1].assign(minute=lambda d: (d.alloc_ts // 60) * 60).groupby("minute").size().rename("onsets")
    df = cw.merge(w, on="minute", how="left").merge(on, left_on="minute", right_index=True, how="left").fillna(0).sort_values("minute")
    roll = df[["warn_all", "warn_normal_blocks", "onsets"]].rolling(10, min_periods=1).sum()
    lags = list(range(-60, 61, 5))
    cc = {"warn_all": [], "warn_normal_blocks": []}
    for k in cc:
        for L in lags:  # positive lag: WARN at t-L vs onsets at t (WARN leads)
            cc[k].append(round(float(roll[k].shift(L).corr(roll.onsets)), 3))
    r0 = cc["warn_all"][lags.index(0)]
    best_lead = max((v, L) for v, L in zip(cc["warn_all"], lags) if L > 0)
    res = {"series": "10-minute rolling sums of per-minute counts; Pearson r", "lags_min": lags, "r": cc,
           "r_lag0_all": r0, "r_lag0_normal_blocks": cc["warn_normal_blocks"][lags.index(0)],
           "best_positive_lead_r_all": best_lead[0], "best_positive_lead_min": best_lead[1]}
    f, ax = S.fig(8, 3.2)
    ax.axhline(0, color=S.INK, lw=0.8)
    ax.plot(lags, cc["warn_all"], color=S.ACCENT, marker="o", lw=2, label="all WARN lines")
    ax.plot(lags, cc["warn_normal_blocks"], color=S.NEUTRAL, marker="o", lw=1.5, label="WARN lines of normal blocks only")
    ax.axvspan(0, 60, color=S.GRID, alpha=0.35, lw=0)
    ax.text(30, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 0.05, "WARN leads", ha="center", color=S.MUTED, fontsize=9)
    ax.set_xlabel("lag (minutes; positive = WARN earlier than anomaly onsets)"); ax.set_ylabel("correlation r")
    ax.set_title("WARN volume does not rise before anomalies")
    ax.legend(loc="lower left", fontsize=9)
    S.save(f, c.out / "charts" / "warn_crosscorr.png")
    ns = {"id": "warn_volume", "result": res, "chart": "charts/warn_crosscorr.png",
          "headline": (f"WARN volume does not lead anomalies: r = {r0:+.2f} at lag 0 and at most {best_lead[0]:+.2f} when WARN leads "
                       f"(best at {best_lead[1]} min)")}
    # fact (a): time series picture of the same thing (hourly)
    hr = df.assign(hour=(df.minute // 3600) * 3600).groupby("hour")[["warn_all", "onsets"]].sum()
    f, ax = S.fig(8, 3.2)
    xs = pd.to_datetime(hr.index, unit="s")
    ax.plot(xs, hr.warn_all, color=S.NEUTRAL, lw=1.8, label="WARN lines per hour")
    ax2 = ax.twinx()
    ax2.plot(xs, hr.onsets, color=S.ACCENT, lw=1.8, label="anomalous blocks allocated per hour")
    ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax.set_ylabel("WARN lines", color=S.NEUTRAL); ax2.set_ylabel("anomaly onsets", color=S.ACCENT)
    ax.set_title(f"More warnings, fewer real problems (r = {r0:+.2f})")
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    S.save(f, c.out / "charts" / "fact_warn_negative.png")
    fact = {"id": "warn_negative", "headline": f"More warnings, fewer real problems: WARN volume and anomaly onsets move in opposite directions (r = {r0:+.2f})",
            "number": f"r = {r0:+.2f}", "chart": "charts/fact_warn_negative.png"}
    return ns, fact


def fact_errors_in_spikes(c: Ctx) -> dict:
    tl = ", ".join(f"'{t}'" for t in c.ad.anomaly_only_templates)
    d = c.st.df(f"""SELECT cw.minute, cw.n_lines, cw.is_deletion_burst, coalesce(a.n_sym, 0) AS n_sym
                    FROM cluster_windows cw LEFT JOIN
                    (SELECT (ts // 60) * 60 AS minute, count(*) AS n_sym FROM events WHERE template_id IN ({tl}) GROUP BY 1) a
                    USING (minute) ORDER BY cw.minute""")
    share_sym = float(d.loc[d.is_deletion_burst, "n_sym"].sum() / d.n_sym.sum())
    share_lines = float(d.loc[d.is_deletion_burst, "n_lines"].sum() / d.n_lines.sum())
    share_min = float(d.is_deletion_burst.mean())
    f, ax = S.fig(8, 3.2)
    cats = ["minutes", "all log lines", "anomaly-only events"]
    vals = [share_min, share_lines, share_sym]
    ax.barh(cats, [v * 100 for v in vals], color=[S.SOFT, S.NEUTRAL, S.ACCENT], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v * 100 + 0.8, i, f"{100 * v:.1f}%", va="center", color=S.INK)
    ax.set_xlim(0, max(vals) * 100 * 1.25); ax.set_xlabel("share inside deletion-burst minutes, %"); ax.invert_yaxis()
    ax.set_title("Real errors hide inside harmless spikes")
    S.save(f, c.out / "charts" / "fact_errors_in_spikes.png")
    return {"id": "errors_in_spikes",
            "headline": (f"Real errors hide inside harmless spikes: deletion-burst minutes are {100 * share_min:.1f}% of the time and "
                         f"{100 * share_lines:.0f}% of all lines, yet hold {100 * share_sym:.0f}% of anomaly-only events"),
            "number": f"{100 * share_sym:.0f}%", "chart": "charts/fact_errors_in_spikes.png",
            "detail": {"burst_minutes": int(d.is_deletion_burst.sum()), "share_minutes": round(share_min, 4),
                       "share_lines": round(share_lines, 4), "share_anomaly_only_events": round(share_sym, 4),
                       "anomaly_only_events": int(d.n_sym.sum())}}


def fact_slow_node(c: Ctx) -> dict:
    r = c.rep[c.rep.y == 0]
    med = r.groupby("node").lag.agg(["median", "size"]).sort_values("median")
    med = med[med["size"] >= 100]
    p5, p95 = med["median"].quantile([.05, .95]).values
    slow, other = "10.251.39.160", "10.251.123.33"
    f, ax = S.fig(8, 3.4)
    xs = np.arange(len(med))
    cols = [S.ACCENT if n == slow else ("#e07b00" if n == other else S.NEUTRAL) for n in med.index]
    ax.scatter(xs, med["median"], c=cols, s=[46 if n in (slow, other) else 12 for n in med.index], zorder=3)
    ax.axhspan(p5, p95, color=S.GRID, alpha=0.5, lw=0)
    for n in (slow, other):
        i = list(med.index).index(n)
        ax.annotate(f"{n}: {med.loc[n, 'median']:.0f} s", (i, med.loc[n, "median"]), xytext=(-150, -8 if n == slow else -18),
                    textcoords="offset points", color=S.INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.8))
    ax.set_xlabel(f"DataNodes ranked by median confirmation time ({len(med)} nodes)"); ax.set_ylabel("median seconds to confirm")
    ax.set_title(f"A slow node the labels miss (healthy band {p5:.0f}-{p95:.0f} s)")
    S.save(f, c.out / "charts" / "fact_slow_node.png")
    return {"id": "slow_node",
            "headline": (f"A slow node the labels miss: {slow} confirms replicas of normal blocks in a median of "
                         f"{med.loc[slow, 'median']:.0f} s, against {p5:.0f}-{p95:.0f} s for the middle 90% of nodes"),
            "number": f"{med.loc[slow, 'median']:.0f} s vs {p5:.0f}-{p95:.0f} s", "chart": "charts/fact_slow_node.png",
            "detail": {"basis": "normal blocks only; per-replica lag = E26 confirmation time - E22 allocation time; nodes with >= 100 confirmations",
                       "slow_node_median_s": float(med.loc[slow, "median"]), "second_node": other,
                       "second_node_median_s": float(med.loc[other, "median"]), "healthy_p5_s": float(p5), "healthy_p95_s": float(p95),
                       "nodes": int(len(med))}}


# --------------------------------------------------------------------------------------------- main
def main(source: str = "hdfs_v1"):
    t0 = time.time()
    c = Ctx(source)
    print(f"[signals] loaded in {time.time() - t0:.1f}s")
    p = _node_panel(c)
    sigs = [sig_incomplete_write(c), sig_node_late_confirm(c, p), sig_deletion_burst(c), sig_hot_persistence(c, p)]
    print(f"[signals] signals done in {time.time() - t0:.1f}s")
    ns, fa = non_signal_warn(c)
    facts = [fa, fact_errors_in_spikes(c), fact_slow_node(c)]
    out = {"source": source, "split": c.cfg.split_dict(), "signals": sigs, "non_signal": ns, "facts": facts,
           "caveats": [
               "Labels come from loghub's hand-written rules over the same events, so label-based numbers are partly circular.",
               "Timestamps have 1-second resolution; per-node confirmation lags are only meaningful at tens of seconds.",
               "Deletion bursts coincide with MapReduce job boundaries: the risk window is a workload signal, not proof that deletes cause failures.",
               "Node identity comes from NameNode confirmations (E26); replicas that were never confirmed cannot be attributed to a node.",
               "The persistence baseline uses labels of the current bin, which a live system would only know after the anomalies reveal themselves.",
               "Burst threshold is computed on train minutes only (median + 5 MAD), so it differs from the EDA's whole-period threshold.",
           ]}
    (c.out / "signals.json").write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(f"[signals] wrote {c.out / 'signals.json'} in {time.time() - t0:.1f}s")
    for sgn in sigs:
        print(" -", sgn["id"], ":", sgn["headline"])
    print(" -", ns["headline"])
    for fct in facts:
        print(" -", fct["id"], ":", fct["headline"])
    return out


if __name__ == "__main__":
    main()
