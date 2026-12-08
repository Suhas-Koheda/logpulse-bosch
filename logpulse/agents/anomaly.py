"""Anomaly Agent (Day 1, no LLM): flags blocks and explains every flag with evidence.

Detectors (each gives a score and a flag per block):
  1. lifecycle   - rules on the block's lifecycle (no training):
                   R1 fewer E26 confirmations than E5 receives
                   R2 fewer than 3 of E9 / E11 / E26 by alloc + grace (session so far)
                   R3 a symptom template is present (catalog is_symptom: E7, E20, E27, E28)
  2. novelty     - the block's lifecycle count vector (templates whose catalog phase is write, replicate or
                   delete; reads and periodic verification depend on the workload, not on block health) was never
                   seen in a NORMAL TRAIN block; score = L1 distance to the nearest normal train vector
  3. random_forest - supervised upper bound on the 29 counts (trained on train, never used as the agent verdict)
Agent verdict = lifecycle OR novelty.

Never uses log level as a symptom, nor loghub's Type/Latency as features (Type is used only for per-type recall).
Run: logpulse detect   ->  artifacts/<source>/anomaly/
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from .. import config as cfgmod
from ..adapters import get_adapter
from ..evaluation.labels import load_labels
from ..pipeline import tables as T
from ..store import TIDS, Store

RULES = {
    "R1": "fewer E26 replica confirmations than E5 receives",
    "R2": "write pipeline incomplete (fewer than 3 of E9/E11/E26) {grace} s after allocation",
    "R3": "symptom template present",
}


def fmt_ts(ts) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def vec_str(v) -> str:
    return " ".join(f"{t}x{int(c)}" for t, c in zip(TIDS, v) if c)


class AnomalyAgent:
    def __init__(self, source: str = "hdfs_v1", cfg=None):
        self.cfg = cfg or cfgmod.load()
        self.source = source
        self.store = Store(source, self.cfg)
        self.adapter = get_adapter(self.cfg, source)
        self.catalog = self.store.catalog()
        self.symptoms = sorted(self.catalog.index[self.catalog["is_symptom"]], key=lambda t: int(t[1:]))
        self.grace = int(self.cfg.params["lifecycle_grace_s"])
        self.out = self.cfg.artifacts_dir(source) / "anomaly"
        (self.out / "models").mkdir(parents=True, exist_ok=True)
        self.m = self.store.count_matrix()                      # full-trace counts, block_id index
        self.log_end = int(self.store.df("SELECT max(ts) AS t FROM events")["t"].iloc[0])
        g = T.session_so_far(self.store.con, self.adapter, self.store.path("events"), self.cfg, self.grace)
        gv = pd.DataFrame(g["count_vector"].to_pylist(), columns=TIDS, index=g["block_id"].to_pylist())
        self.m_grace = gv.reindex(self.m.index).fillna(0).astype("int32")
        self.lc = [t for t in TIDS if self.catalog.loc[t, "phase"] in ("write", "replicate", "delete")]
        self.normal_vectors = None
        self.rf = None

    # ---------------- training (uses labels: training-target code) ----------------
    def fit(self):
        lab = load_labels(self.source, self.cfg)["label"].reindex(self.m.index)
        tr = self.m["split"] == "train"
        X = self.m.loc[tr, TIDS]
        vc = self.m.loc[tr & (lab == 0), self.lc].value_counts()
        self.normal_vectors = np.array([list(k) for k in vc.index], dtype=np.int32)
        self.normal_vector_counts = vc.values
        self.rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1, class_weight=None)
        self.rf.fit(X.values, lab[tr].values)
        self._save_models(int(tr.sum()), int((lab[tr] == 1).sum()))
        return self

    def _save_models(self, n_train, n_train_anom):
        meta = {"source": self.source, "split": self.cfg.split_dict(), "features": TIDS,
                "feature_source": "block_sessions.count_vector (full trace)", "trained_on": "split == 'train'",
                "n_train_blocks": n_train, "n_train_anomalous": n_train_anom,
                "sklearn": sklearn.__version__, "python": platform.python_version(),
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        joblib.dump(self.rf, self.out / "models" / "random_forest.joblib")
        (self.out / "models" / "random_forest.meta.json").write_text(json.dumps(
            {**meta, "model": "RandomForestClassifier", "params": self.rf.get_params(), "threshold": 0.5}, indent=2, default=str))
        (self.out / "models" / "novelty_normal_vectors.json").write_text(json.dumps(
            {**meta, "model": "count-vector novelty", "features": self.lc, "trained_on": "split == 'train' and label == 0",
             "vectors": [{"vector": v.tolist(), "n_blocks": int(c)} for v, c in zip(self.normal_vectors, self.normal_vector_counts)]}))
        (self.out / "models" / "lifecycle_rules.json").write_text(json.dumps(
            {**meta, "model": "lifecycle rules (no training)", "rules": {k: v.format(grace=self.grace) for k, v in RULES.items()},
             "symptom_templates": self.symptoms, "grace_s": self.grace}, indent=2))

    # ---------------- scoring ----------------
    def score(self) -> pd.DataFrame:
        m, g = self.m, self.m_grace
        d = pd.DataFrame(index=m.index)
        d["split"] = m["split"]
        d["r1_e26_lt_e5"] = m["E26"] < m["E5"]
        pending = (m["alloc_ts"] + self.grace) > self.log_end
        d["r2_incomplete_at_grace"] = (g[["E9", "E11", "E26"]].min(axis=1) < 3) & ~pending
        d["r3_symptom"] = m[self.symptoms].sum(axis=1) > 0
        d["lifecycle_score"] = d[["r1_e26_lt_e5", "r2_incomplete_at_grace", "r3_symptom"]].sum(axis=1).astype("int8")
        d["lifecycle_flag"] = d["lifecycle_score"] > 0
        # novelty: L1 distance to nearest normal train vector, computed per distinct vector
        X = m[TIDS].values
        uniq, inv = np.unique(m[self.lc].values, axis=0, return_inverse=True)
        dist = np.abs(uniq[:, None, :] - self.normal_vectors[None, :, :]).sum(axis=2)
        d["novelty_distance"] = dist.min(axis=1)[inv.ravel()].astype("int32")
        d["novelty_flag"] = d["novelty_distance"] > 0
        d["rf_proba"] = self.rf.predict_proba(X)[:, 1].astype("float32")
        d["rf_flag"] = d["rf_proba"] >= 0.5
        d["agent_flag"] = d["lifecycle_flag"] | d["novelty_flag"]
        self.scores = d
        return d

    def triage_spikes(self) -> dict:
        """A volume burst with a high delete_share is a normal deletion storm, not an anomaly."""
        q = json.loads((self.store.dir / "quality_report.json").read_text())
        thr = q["cluster_windows"]["threshold_lines_per_min"]
        share = float(self.cfg.params["burst_min_delete_share"])
        cw = self.store.df(f"SELECT minute, n_lines, n_blocks_allocated, delete_share FROM cluster_windows WHERE n_lines > {thr} ORDER BY n_lines DESC")
        cw["verdict"] = np.where(cw.delete_share >= share, "normal deletion storm",
                                 np.where(cw.n_blocks_allocated > 0, "write-phase volume (workload, not a symptom)", "unexplained volume spike: review"))
        top = cw.head(10).assign(time=lambda x: x.minute.map(fmt_ts))
        return {"threshold_lines_per_min": thr, "high_volume_minutes": int(len(cw)),
                "verdict_counts": cw.verdict.value_counts().to_dict(),
                "top10": top[["time", "n_lines", "delete_share", "n_blocks_allocated", "verdict"]].round(3).to_dict("records"),
                "rule": f"n_lines > {thr} and delete_share >= {share} => normal deletion storm (never an anomaly by itself)"}

    # ---------------- evidence ----------------
    def explain(self, block_id: str, max_lines: int = 30) -> dict:
        r = self.scores.loc[block_id]
        m, g = self.m.loc[block_id], self.m_grace.loc[block_id]
        fired = []
        if r.r1_e26_lt_e5:
            fired.append({"rule": "R1", "text": RULES["R1"], "detail": f"E5 receives={int(m.E5)}, E26 confirmations={int(m.E26)}"})
        if r.r2_incomplete_at_grace:
            fired.append({"rule": "R2", "text": RULES["R2"].format(grace=self.grace),
                          "detail": f"by +{self.grace}s: E9={int(g.E9)}, E11={int(g.E11)}, E26={int(g.E26)} (expected 3 each)"})
        if r.r3_symptom:
            present = {t: int(m[t]) for t in self.symptoms if m[t] > 0}
            fired.append({"rule": "R3", "text": RULES["R3"],
                          "detail": "; ".join(f"{t} x{c}: {self.catalog.loc[t, 'meaning']}" for t, c in present.items())})
        v = m[TIDS].values.astype(int)
        vl = m[self.lc].values.astype(int)
        k = int(np.abs(self.normal_vectors - vl).sum(axis=1).argmin())
        ref = self.normal_vectors[k]
        diff = vl - ref
        missing = [{"template_id": t, "meaning": self.catalog.loc[t, "meaning"], "expected": int(e), "got": int(c)}
                   for t, c, e, dd in zip(self.lc, vl, ref, diff) if dd < 0]
        extra = [{"template_id": t, "meaning": self.catalog.loc[t, "meaning"], "expected": int(e), "got": int(c)}
                 for t, c, e, dd in zip(self.lc, vl, ref, diff) if dd > 0]
        lines = self.store.block_lines([block_id], limit_per_block=max_lines)
        return {
            "block_id": block_id, "split": r.split, "flagged": bool(r.agent_flag),
            "time_window": {"alloc": fmt_ts(m.alloc_ts), "first": fmt_ts(m.first_ts), "last": fmt_ts(m.last_ts),
                            "alloc_ts": int(m.alloc_ts), "last_ts": int(m.last_ts)},
            "detectors": {
                "lifecycle": {"flag": bool(r.lifecycle_flag), "rules_fired": fired},
                "novelty": {"flag": bool(r.novelty_flag), "distance_to_nearest_normal": int(r.novelty_distance),
                            "nearest_normal_vector": " ".join(f"{t}x{int(c)}" for t, c in zip(self.lc, ref) if c),
                            "nearest_normal_train_blocks": int(self.normal_vector_counts[k]),
                            "compared_templates": "write/replicate/delete phases (reads and verification ignored)"},
                "random_forest": {"flag": bool(r.rf_flag), "p_anomaly": round(float(r.rf_proba), 3), "role": "supervised upper bound only"},
            },
            "block_vector": vec_str(v),
            "missing_vs_nearest_normal": missing, "extra_vs_nearest_normal": extra,
            "lines": [{"event_id": x.event_id, "ts": int(x.ts), "time": fmt_ts(x.ts), "template_id": x.template_id, "body": x.body}
                      for x in lines.itertuples()],
        }

    # ---------------- evaluation (uses labels) ----------------
    def evaluate(self) -> dict:
        lab = load_labels(self.source, self.cfg).reindex(self.scores.index)
        y = lab["label"] == 1
        typ = lab["type"]
        warn_blocks = set(self.store.df("SELECT DISTINCT unnest(block_ids) AS b FROM events WHERE severity_raw = 'WARN'")["b"])
        warn_flag = pd.Series(self.scores.index.isin(list(warn_blocks)), index=self.scores.index)
        dets = [
            ("lifecycle", "Lifecycle rules (R1 or R2 or R3)", self.scores.lifecycle_flag),
            ("r1", "R1 alone: fewer E26 than E5", self.scores.r1_e26_lt_e5),
            ("r2", f"R2 alone: incomplete pipeline at +{self.grace}s", self.scores.r2_incomplete_at_grace),
            ("r3", "R3 alone: symptom template (E7/E20/E27/E28)", self.scores.r3_symptom),
            ("novelty", "Lifecycle-vector novelty (unseen in normal train)", self.scores.novelty_flag),
            ("agent", "Agent verdict: lifecycle OR novelty", self.scores.agent_flag),
            ("random_forest", "RandomForest on 29 counts (supervised upper bound)", self.scores.rf_flag),
            ("warn_reference", "Reference only, not a detector: any WARN line", warn_flag),
        ]
        out = []
        for key, name, flag in dets:
            row = {"id": key, "name": name, "per_split": {}, "recall_by_type": {}}
            for sp in ["validation", "test"]:
                s = self.scores.split == sp
                f, yy = flag[s], y[s]
                tp, fp, fn = int((f & yy).sum()), int((f & ~yy).sum()), int((~f & yy).sum())
                p = tp / (tp + fp) if tp + fp else 0.0
                rc = tp / (tp + fn) if tp + fn else 0.0
                row["per_split"][sp] = {"precision": round(p, 4), "recall": round(rc, 4),
                                        "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
                                        "tp": tp, "fp": fp, "fn": fn, "flagged": int(f.sum())}
                tt = typ[s & y]
                rbt = {}
                for t, n in tt.value_counts().items():
                    if n >= 20:
                        idx = tt.index[tt == t]
                        rbt[str(int(t))] = {"n": int(n), "recall": round(float(flag.loc[idx].mean()), 4)}
                row["recall_by_type"][sp] = dict(sorted(rbt.items(), key=lambda kv: -kv[1]["n"]))
            out.append(row)
        return {"source": self.source, "split": self.cfg.split_dict(),
                "split_sizes": {sp: {"blocks": int((self.scores.split == sp).sum()), "anomalous": int(y[self.scores.split == sp].sum())}
                                for sp in ["train", "validation", "test"]},
                "detectors": out,
                "notes": [
                    "The dataset's labels were produced by hand-written rules over these same HDFS events, so high scores are partly circular.",
                    "Detection here uses each block's full trace (offline). Early prediction from partial traces is Day 2.",
                    "Log level is never used as a symptom; the WARN row is shown only to demonstrate why.",
                    "Anomaly Type codes are used only to report recall per type; their meanings are inferred, not documented.",
                ]}

    def examples(self, per_type: int = 1) -> list:
        lab = load_labels(self.source, self.cfg).reindex(self.scores.index)
        s = self.scores
        ev = s.split.isin(["validation", "test"])
        picks = []
        for t in [5, 31, 3, 0, 4, 1, 21, 7]:
            c = s.index[ev & s.agent_flag & (lab.label == 1) & (lab.type == t)]
            if len(c) == 0:
                c = s.index[s.agent_flag & (lab.label == 1) & (lab.type == t)]
            if len(c):
                picks.append(("caught", f"type {t}", sorted(c)[0]))
        fn = s.index[ev & ~s.agent_flag & (lab.label == 1)]
        if len(fn):
            picks.append(("missed", f"type {int(lab.loc[sorted(fn)[0], 'type'])}", sorted(fn)[0]))
        fp = s.index[ev & s.agent_flag & (lab.label == 0)]
        if len(fp):
            picks.append(("false_positive", "normal", sorted(fp)[0]))
        return [{"kind": k, "label_note": note, **self.explain(b)} for k, note, b in picks]


def main(source: str = "hdfs_v1"):
    t0 = time.time()
    agent = AnomalyAgent(source).fit()
    print(f"fit done in {time.time() - t0:.1f}s; normal train vectors: {len(agent.normal_vectors)}")
    sc = agent.score()
    sc.reset_index(names="block_id").to_parquet(agent.out / "scores.parquet", index=False)
    ev = agent.evaluate()
    ev["spike_triage"] = agent.triage_spikes()
    (agent.out / "evaluation.json").write_text(json.dumps(ev, indent=2))
    ex = agent.examples()
    (agent.out / "evidence_examples.json").write_text(json.dumps(ex, indent=2))
    print(f"{'detector':58s} {'split':10s} {'P':>6s} {'R':>6s} {'F1':>6s} {'flagged':>8s}")
    for d in ev["detectors"]:
        for sp, r in d["per_split"].items():
            print(f"{d['name'][:58]:58s} {sp:10s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['flagged']:8,d}")
    print("spike triage:", ev["spike_triage"]["verdict_counts"])
    print(f"examples: {[(e['kind'], e['label_note']) for e in ex]}")
    print(f"done in {time.time() - t0:.1f}s -> {agent.out}")
