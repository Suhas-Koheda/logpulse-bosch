"""Labels: the ONLY module that reads them. Used by onboarding (label check), training targets and evaluation.

Guard: while a feature build is running (feature_context()), every read here raises LabelAccessError.
The feature builder never imports this module; tests/test_core.py proves both properties.
"""

from __future__ import annotations

import contextlib
import contextvars

import numpy as np
import pandas as pd

from . import storage
from .paths import canonical_dir, labels_dir

_IN_FEATURES = contextvars.ContextVar("in_feature_build", default=False)


class LabelAccessError(PermissionError):
    pass


@contextlib.contextmanager
def feature_context():
    tok = _IN_FEATURES.set(True)
    try:
        yield
    finally:
        _IN_FEATURES.reset(tok)


def _guard():
    if _IN_FEATURES.get():
        raise LabelAccessError("labels may not be read while features are being built")


# ------------------------------------------------------------------ build (onboarding)
def build_labels(prof) -> dict:
    """Writes labels.parquet: entity_id, label (0/1), reveal_ts (first time the anomaly shows; null for normal)."""
    _guard()
    ds = prof["dataset"]
    cdir, ldir = canonical_dir(ds), labels_dir(ds)
    con = storage.connect()
    ent = storage.scan(cdir / "entities.parquet")
    src = prof["label_source"]
    if src["type"] == "file":
        raw = pd.read_csv(src["path"], dtype=str, usecols=[src["key_column"], src["label_column"]])
        lab = pd.DataFrame(
            {
                "entity_key": raw[src["key_column"]],
                "label": raw[src["label_column"]].isin(src["positive_values"]).astype("int8"),
            }
        )
        con.register("lab", lab)
        # reveal_ts: first event of a template never seen in NORMAL TRAIN entities; else the entity's last event
        con.execute(f"""CREATE TABLE el AS
            SELECT e.entity_id, e.split, e.end_ts, coalesce(l.label, 0)::TINYINT AS label, l.label IS NULL AS unlabelled
            FROM {ent} e LEFT JOIN lab l ON l.entity_key = e.entity_key""")
        con.execute(f"""CREATE TABLE et AS SELECT ee.entity_id, ev.ts, ev.template_id
            FROM {storage.scan(cdir / "event_entity.parquet")} ee JOIN {storage.scan(cdir / "events.parquet")} ev USING (event_id)""")
        out = con.execute("""
            WITH normal_tpl AS (SELECT DISTINCT et.template_id FROM et JOIN el USING (entity_id) WHERE el.split = 'train' AND el.label = 0),
                 first_bad AS (SELECT et.entity_id, min(et.ts) AS t FROM et JOIN el USING (entity_id)
                               WHERE el.label = 1 AND et.template_id NOT IN (SELECT template_id FROM normal_tpl) GROUP BY 1)
            SELECT el.entity_id, el.label, CASE WHEN el.label = 1 THEN coalesce(fb.t, el.end_ts) END AS reveal_ts,
                   el.unlabelled, fb.t IS NOT NULL AS revealed_by_new_template
            FROM el LEFT JOIN first_bad fb USING (entity_id) ORDER BY el.entity_id""").df()
    else:
        lt = storage.scan(ldir / "label_times.parquet")
        out = con.execute(f"""
            SELECT e.entity_id, (min(l.ts) IS NOT NULL)::TINYINT AS label, min(l.ts) AS reveal_ts, FALSE AS unlabelled,
                   FALSE AS revealed_by_new_template
            FROM {ent} e LEFT JOIN {lt} l ON l.key = e.entity_key AND l.ts >= e.start_ts AND l.ts < e.end_ts
            GROUP BY e.entity_id ORDER BY e.entity_id""").df()
    out[["entity_id", "label", "reveal_ts"]].to_parquet(ldir / "labels.parquet", index=False)
    return {
        "entities": len(out),
        "positives": int(out.label.sum()),
        "unlabelled_entities": int(out.unlabelled.sum()),
        "revealed_by_new_template": int(out.revealed_by_new_template.sum()),
    }


def load_labels(dataset: str) -> pd.DataFrame:
    _guard()
    return pd.read_parquet(labels_dir(dataset) / "labels.parquet").set_index("entity_id")


# ------------------------------------------------------------------ targets (training / evaluation only)
def targets(prof, entities: pd.DataFrame, horizon: int | None) -> pd.DataFrame:
    """Per entity: y (final truth) and reveal (when it became known).
    session mode: y = entity label (horizon only limits the features, not the target).
    window mode, horizon H: y = a labelled line for the same key in (end + lead_margin, end + H].
    window mode, horizon None (full trace): y = a labelled line inside the window itself."""
    _guard()
    ds = prof["dataset"]
    if prof["grouping"]["mode"] == "session" or horizon is None:
        lab = load_labels(ds).reindex(entities.entity_id)
        return pd.DataFrame(
            {
                "entity_id": entities.entity_id.values,
                "y": lab.label.fillna(0).astype(int).values,
                "reveal": lab.reveal_ts.values,
            }
        )
    lead = int(prof["lead_margin_s"])
    lt = pd.read_parquet(labels_dir(ds) / "label_times.parquet").sort_values("ts")
    q = entities[["entity_id", "entity_key", "end_ts"]].copy()
    q["from_ts"] = q.end_ts + lead + 1
    q = q.sort_values("from_ts")
    m = pd.merge_asof(
        q,
        lt.rename(columns={"key": "entity_key", "ts": "next_label_ts"}),
        left_on="from_ts",
        right_on="next_label_ts",
        by="entity_key",
        direction="forward",
    )
    m["y"] = (m.next_label_ts.notna() & (m.next_label_ts <= m.end_ts + horizon)).astype(int)
    m["reveal"] = np.where(m.y == 1, m.next_label_ts, np.nan)
    return m.set_index("entity_id").reindex(entities.entity_id)[["y", "reveal"]].reset_index()


def train_target(t: pd.DataFrame, boundary: int) -> np.ndarray:
    """Known-by-cut-off rule: positive for training only if revealed before the split boundary."""
    return ((t.y.values == 1) & (pd.to_numeric(t.reveal, errors="coerce").values < boundary)).astype(int)
