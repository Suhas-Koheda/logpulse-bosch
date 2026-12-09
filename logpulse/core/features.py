"""Generic per-entity features. No dataset names, no template ids, no source-specific fields.

Point-in-time guard: build() computes every entity's cut-off itself (as_of = start_ts + offset, capped by now_ts)
and filters events with ts <= as_of in SQL before anything else happens. Callers cannot pass events in.
Label guard: build() and FeatureSpec.fit() run inside labels.feature_context(); this module never imports the
label reader, and any label read during a build raises LabelAccessError.

Feature families
  count:<tpl>        count of each template (vocabulary from train entities; workload-swinging templates clipped)
  first_s:<tpl>      seconds from entity start to the template's first occurrence (+1; 0 = absent), top-K templates
  n_events, duration_s, last_event_s, max_gap_s, mean_gap_s
  oor_*              out-of-range flags: counts / gaps / event totals beyond the 99.9th pct of normal train entities
  markov_*           transition surprise under a first-order Markov chain of normal train entities (start/end states)
  nn_*               missing / extra events against the nearest normal count vector (computed on unique vectors)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import storage
from .labels import feature_context
from .paths import canonical_dir
from .templating import UNSEEN

OTHER = "__other__"
FEATURE_VERSION = "4"  # bump when feature definitions/selection change: part of the dataset fingerprint
START, END = "__start__", "__end__"
ALPHA = 0.1


def _unique_rows(M):
    """Unique rows of a sparse matrix without densifying it: (dense unique rows, inverse index)."""
    M = sp.csr_matrix(M)
    M.sort_indices()
    h = np.zeros(M.shape[0], dtype=np.uint64)
    rows = np.repeat(np.arange(M.shape[0]), np.diff(M.indptr))
    mix = (M.indices.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (
        M.data.astype(np.float64).view(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
    )
    mix = (mix ^ (mix >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
    np.add.at(h, rows, mix)
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    return M[first].toarray(), inv.ravel()


def _entity_events(dataset: str):
    """Materialised (entity_id, seq, ts, template_id), derived from the contract tables once per dataset."""
    d = canonical_dir(dataset)
    p = d / "entity_events.parquet"
    if not p.exists() or p.stat().st_mtime < (d / "events.parquet").stat().st_mtime:
        con = storage.connect()
        try:
            con.execute(
                f"""COPY (SELECT ee.entity_id, ev.seq, ev.ts, ev.template_id
                FROM {storage.scan(d / "event_entity.parquet")} ee
                JOIN {storage.scan(d / "events.parquet")} ev USING (event_id))
                TO {storage.sql_literal(p)} (FORMAT parquet, COMPRESSION zstd)"""
            )
        finally:
            con.close()
    return p


def _query(con, dataset, ents: pd.DataFrame, offset, now_ts, add_end: bool):
    """ents: entity_id, start_ts. Registers table e (point-in-time filtered events) on con."""
    q = ents[["entity_id", "start_ts"]].copy()
    q["as_of"] = q.start_ts + (offset if offset is not None else 10**12)
    if now_ts is not None:
        q["as_of"] = q.as_of.clip(upper=int(now_ts))
    con.register("q", q)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE e AS
        SELECT x.entity_id, x.seq, x.ts, x.template_id, q.start_ts
        FROM {storage.scan(_entity_events(dataset))} x JOIN q USING (entity_id) WHERE x.ts <= q.as_of""")
    con.execute("""CREATE OR REPLACE TEMP TABLE evl AS
        SELECT *, ts - lag(ts) OVER w AS gap, coalesce(lag(template_id) OVER w, '__start__') AS prev,
               row_number() OVER (PARTITION BY entity_id ORDER BY ts DESC, seq DESC) AS rn_desc
        FROM e WINDOW w AS (PARTITION BY entity_id ORDER BY ts, seq)""")


@dataclass
class FeatureSpec:
    offset: int | None
    add_end: bool
    vocab: list = field(default_factory=list)
    caps: dict = field(default_factory=dict)  # template -> clip cap (workload-swinging templates)
    workload: list = field(default_factory=list)  # templates whose counts swing with workload (detected from data)
    nn_vocab: list = field(
        default_factory=list
    )  # templates used in the nearest-normal comparison (vocab minus workload)
    neutral_unseen: bool = True  # UNSEEN events are left out of Markov, nearest-normal and out-of-range
    # features (vocabulary novelty is a drift signal); count:UNSEEN stays
    count_p999: dict = field(default_factory=dict)
    gap_p999: float = math.inf
    n_events_p999: float = math.inf
    first_k: list = field(default_factory=list)
    markov: pd.DataFrame | None = None  # prev, cur, logp
    markov_unseen: dict = field(default_factory=dict)  # prev -> logp for an unseen transition
    markov_floor: float = -20.0
    normal_ref: np.ndarray | None = None
    normal_ref_freq: np.ndarray | None = None
    template_freq: dict = field(default_factory=dict)  # train template frequencies (drift check)

    # ------------------------------------------------------------- fit (statistics only; receives ids, not labels)
    @classmethod
    def fit(
        cls,
        dataset,
        entities: pd.DataFrame,
        train_ids,
        normal_train_ids,
        offset,
        add_end,
        max_vocab=300,
        first_k=60,
        max_ref=2000,
        now_ts=None,
    ):
        """now_ts: the training boundary; statistics only see events that had happened by then."""
        with feature_context():
            spec = cls(offset=offset, add_end=add_end)
            con = storage.connect()
            ents = entities[entities.entity_id.isin(set(train_ids))]
            _query(con, dataset, ents, offset, now_ts, add_end)
            tf = con.execute("SELECT template_id, count(*) AS n FROM e GROUP BY 1 ORDER BY n DESC, template_id").df()
            spec.template_freq = dict(zip(tf.template_id, (tf.n / tf.n.sum()).round(8), strict=False))
            vocab = [t for t in tf.template_id if t != UNSEEN][:max_vocab]
            spec.vocab = [*vocab, UNSEEN, OTHER]
            spec.first_k = vocab[:first_k]
            normal = set(normal_train_ids)
            con.register("nids", pd.DataFrame({"entity_id": sorted(normal)}))
            con.execute("CREATE OR REPLACE TEMP TABLE en AS SELECT evl.* FROM evl JOIN nids USING (entity_id)")
            # counts of normal entities -> caps, p99.9, reference vectors
            nc = con.execute("SELECT entity_id, template_id, count(*) AS n FROM en GROUP BY 1, 2").df()
            ids = pd.Index(sorted(normal & set(nc.entity_id)))
            M = spec._counts_matrix(nc, ids, clip=False)
            Mc_ = M.tocsc()
            n_rows = M.shape[0]
            for j, t in enumerate(spec.vocab):
                pos = Mc_.data[Mc_.indptr[j] : Mc_.indptr[j + 1]].astype(float)
                col = np.zeros(n_rows)
                col[: len(pos)] = pos  # order is irrelevant for a quantile
                spec.count_p999[t] = float(np.quantile(col, 0.999)) if n_rows else 0.0
                # workload template: count over normal entities is over-dispersed (var/mean > 1) and not rare
                if t not in (UNSEEN, OTHER) and n_rows and len(pos) >= max(20, 0.005 * n_rows):
                    mean = col.mean()
                    if mean > 0 and col.var() / mean > 1.0:
                        spec.workload.append(t)
                        spec.caps[t] = float(np.quantile(pos, 0.99))
            spec.nn_vocab = [t for t in spec.vocab if t not in set(spec.workload) and t != UNSEEN]
            agg = con.execute("SELECT entity_id, count(*) AS n, max(gap) AS max_gap FROM en GROUP BY 1").df()
            spec.n_events_p999 = float(agg.n.quantile(0.999)) if len(agg) else math.inf
            spec.gap_p999 = float(agg.max_gap.dropna().quantile(0.999)) if agg.max_gap.notna().any() else math.inf
            # Markov chain on normal sequences
            tr = con.execute(
                f"SELECT prev, template_id AS cur, count(*) AS n FROM en WHERE template_id <> '{UNSEEN}' AND prev <> '{UNSEEN}' GROUP BY 1, 2"
            ).df()
            if add_end:
                tr_end = con.execute(
                    f"SELECT template_id AS prev, '__end__' AS cur, count(*) AS n FROM en WHERE rn_desc = 1 AND template_id <> '{UNSEEN}' GROUP BY 1"
                ).df()
                tr = pd.concat([tr, tr_end], ignore_index=True)
            states = len(set(tr.cur)) + 1
            tot = tr.groupby("prev").n.sum()
            tr["logp"] = np.log((tr.n + ALPHA) / (tr.prev.map(tot) + ALPHA * states))
            spec.markov = tr[["prev", "cur", "logp"]]
            spec.markov_unseen = {p: float(np.log(ALPHA / (n + ALPHA * states))) for p, n in tot.items()}
            spec.markov_floor = float(min(spec.markov_unseen.values(), default=-20.0)) - 1.0
            # nearest-normal reference: most frequent unique normal vectors over the non-workload templates
            Mc = M[:, spec._nn_cols()]
            if Mc.shape[0]:
                uniq, inv = _unique_rows(Mc)
                freq = np.bincount(inv)
                order = np.argsort(-freq, kind="stable")[:max_ref]
                spec.normal_ref, spec.normal_ref_freq = uniq[order].astype(np.float32), freq[order]
            return spec

    # ------------------------------------------------------------- helpers
    def _nn_cols(self):
        nn = self.nn_vocab or [t for t in self.vocab if t not in set(self.workload)]
        idx = {t: j for j, t in enumerate(self.vocab)}
        return np.array([idx[t] for t in nn], dtype=np.int64)

    def _counts_matrix(self, cdf, ids: pd.Index, clip=True):
        col = {t: j for j, t in enumerate(self.vocab)}
        other = col[OTHER]
        r = ids.get_indexer(cdf.entity_id)
        keep = r >= 0
        c = cdf.template_id[keep].map(lambda t: col.get(t, other)).values
        M = sp.csr_matrix((cdf.n[keep].values.astype(np.float32), (r[keep], c)), shape=(len(ids), len(self.vocab)))
        M.sum_duplicates()
        return self._clip(M) if clip else M

    def _clip(self, M):
        if not self.caps:
            return M
        M = M.tocsc(copy=True)
        for t, cap in self.caps.items():
            j = self.vocab.index(t)
            M.data[M.indptr[j] : M.indptr[j + 1]] = np.minimum(M.data[M.indptr[j] : M.indptr[j + 1]], cap)
        return M.tocsr()

    def feature_names(self):
        return (
            [f"count:{t}" for t in self.vocab]
            + [f"first_s:{t}" for t in self.first_k]
            + [
                "n_events",
                "duration_s",
                "last_event_s",
                "max_gap_s",
                "mean_gap_s",
                "oor_n_templates",
                "oor_gap",
                "oor_n_events",
                "markov_sum",
                "markov_mean",
                "markov_max",
                "markov_unseen",
                "markov_end",
                "nn_missing",
                "nn_extra",
                "nn_distance",
                "nn_ref_log_freq",
            ]
        )

    # ------------------------------------------------------------- transform
    def build(self, dataset, entities: pd.DataFrame, now_ts=None):
        """entities: entity_id, start_ts. Returns (CSR matrix in entities' order, feature names, info)."""
        with feature_context():
            con = storage.connect()
            _query(con, dataset, entities, self.offset, now_ts, self.add_end)
            ids = pd.Index(entities.entity_id.values)
            cnt = con.execute(
                "SELECT entity_id, template_id, count(*) AS n, min(ts - start_ts) AS first_s FROM e GROUP BY 1, 2"
            ).df()
            C = self._counts_matrix(cnt, ids)
            fk = {t: j for j, t in enumerate(self.first_k)}
            f = cnt[cnt.template_id.isin(fk)]
            r = ids.get_indexer(f.entity_id)
            F = sp.csr_matrix(
                ((f.first_s.values + 1).astype(np.float32), (r, f.template_id.map(fk).values)),
                shape=(len(ids), len(self.first_k)),
            )
            base = (
                con.execute("""SELECT entity_id, count(*) AS n_events, max(ts) - min(ts) AS duration_s, max(ts) - any_value(start_ts) AS last_event_s,
                                         coalesce(max(gap), 0) AS max_gap_s, coalesce(avg(gap), 0) AS mean_gap_s FROM evl GROUP BY 1""")
                .df()
                .set_index("entity_id")
                .reindex(ids)
            )
            con.register("mk", self.markov)
            con.register(
                "mu", pd.DataFrame({"prev": list(self.markov_unseen), "lp": list(self.markov_unseen.values())})
            )
            neutral = getattr(self, "neutral_unseen", False)
            skip = f" AND x.template_id <> '{UNSEEN}' AND x.prev <> '{UNSEEN}'" if neutral else ""
            skip_end = f" AND x.template_id <> '{UNSEEN}'" if neutral else ""
            end_sql = (
                f""" UNION ALL SELECT x.entity_id, coalesce(mk.logp, mu.lp, {self.markov_floor}) AS lp, mk.logp IS NULL AS unseen, TRUE AS is_end
                         FROM evl x LEFT JOIN mk ON mk.prev = x.template_id AND mk.cur = '__end__' LEFT JOIN mu ON mu.prev = x.template_id WHERE x.rn_desc = 1{skip_end}"""
                if self.add_end
                else ""
            )
            mkv = (
                con.execute(f"""SELECT entity_id, -sum(lp) AS markov_sum, -avg(lp) AS markov_mean, -min(lp) AS markov_max,
                                         sum(unseen::INT) AS markov_unseen, coalesce(-sum(CASE WHEN is_end THEN lp END), 0) AS markov_end
                                  FROM (SELECT x.entity_id, coalesce(mk.logp, mu.lp, {self.markov_floor}) AS lp, mk.logp IS NULL AS unseen, FALSE AS is_end
                                        FROM evl x LEFT JOIN mk ON mk.prev = x.prev AND mk.cur = x.template_id LEFT JOIN mu ON mu.prev = x.prev
                                        WHERE TRUE{skip}{end_sql})
                                  GROUP BY 1""")
                .df()
                .set_index("entity_id")
                .reindex(ids)
            )
            wl = set(self.workload)
            p999 = np.array(
                [np.inf if (t in wl or (neutral and t == UNSEEN)) else self.count_p999.get(t, 0.0) for t in self.vocab],
                dtype=np.float32,
            )
            oor_t = self._oor_counts(C, p999)
            dense = pd.DataFrame(index=ids)
            for k in ["n_events", "duration_s", "last_event_s", "max_gap_s", "mean_gap_s"]:
                dense[k] = base[k].fillna(0).values
            dense["oor_n_templates"] = oor_t
            dense["oor_gap"] = (dense.max_gap_s > self.gap_p999).astype(np.float32)
            dense["oor_n_events"] = (dense.n_events > self.n_events_p999).astype(np.float32)
            for k in ["markov_sum", "markov_mean", "markov_max", "markov_unseen", "markov_end"]:
                dense[k] = mkv[k].fillna(0).values
            nn = self._nearest_normal(C)
            for k, v in nn.items():
                dense[k] = v
            X = sp.hstack([C, F, sp.csr_matrix(dense.values.astype(np.float32))], format="csr")
            info = {
                "events_used": int(con.execute("SELECT count(*) FROM e").fetchall()[0][0]),
                "max_event_ts_minus_as_of": int(
                    con.execute("SELECT coalesce(max(e.ts - q.as_of), -1) FROM e JOIN q USING (entity_id)").fetchall()[
                        0
                    ][0]
                ),
            }
            return X, self.feature_names(), info

    @staticmethod
    def _oor_counts(C, p999):
        C = C.tocoo()
        over = C.data > p999[C.col]
        return np.bincount(C.row[over], minlength=C.shape[0]).astype(np.float32)

    def _nearest_normal(self, C):
        n = C.shape[0]
        out = {
            "nn_missing": np.zeros(n, np.float32),
            "nn_extra": np.zeros(n, np.float32),
            "nn_distance": np.zeros(n, np.float32),
            "nn_ref_log_freq": np.zeros(n, np.float32),
        }
        if self.normal_ref is None or n == 0:
            return out
        R = self.normal_ref
        if R.shape[1] != C.shape[1]:  # reference covers the non-workload templates only
            C = C[:, self._nn_cols()]
        U, inv = _unique_rows(C)  # compute on unique vectors only
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        best = np.zeros(len(U), dtype=np.int64)
        for s in range(0, len(U), 4096):
            u = U[s : s + 4096]
            if len(R) <= 64:
                d = np.abs(u[:, None, :] - R[None, :, :]).sum(axis=2)
                best[s : s + 4096] = d.argmin(axis=1)
            else:  # cosine shortlist, exact L1 among the top 8
                sim = (u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)) @ Rn.T
                cand = np.argpartition(-sim, min(8, len(R) - 1), axis=1)[:, :8]
                d = np.abs(u[:, None, :] - R[cand]).sum(axis=2)
                best[s : s + 4096] = cand[np.arange(len(u)), d.argmin(axis=1)]
        ref = R[best]
        diff = U - ref
        miss = np.clip(-diff, 0, None).sum(axis=1)
        extra = np.clip(diff, 0, None).sum(axis=1)
        out["nn_missing"], out["nn_extra"] = miss[inv].astype(np.float32), extra[inv].astype(np.float32)
        out["nn_distance"] = (miss + extra)[inv].astype(np.float32)
        out["nn_ref_log_freq"] = np.log1p(self.normal_ref_freq[best])[inv].astype(np.float32)
        self._last_best = (best, inv)
        return out

    def nearest_normal_vector(self, C_row) -> np.ndarray | None:
        """Nearest normal count vector for one entity (used for explanations), over the full vocabulary.
        C_row: the entity's count vector (len(vocab)) or a full feature row (the first len(vocab) columns are counts).
        Workload templates are not part of the comparison; the returned vector copies the entity's own values there."""
        if self.normal_ref is None:
            return None
        u = C_row.toarray().ravel() if sp.issparse(C_row) else np.asarray(C_row).ravel()
        u = u[: len(self.vocab)].astype(np.float32)
        cols = self._nn_cols()
        R = self.normal_ref
        if R.shape[1] == len(self.vocab):  # bundles from before the workload exclusion
            return R[np.abs(R - u).sum(axis=1).argmin()]
        best = R[np.abs(R - u[cols]).sum(axis=1).argmin()]
        out = u.copy()
        out[cols] = best
        return out
