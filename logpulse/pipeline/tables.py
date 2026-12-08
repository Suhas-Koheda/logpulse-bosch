"""Contract table builders (DuckDB over events.parquet). Source semantics come from the adapter.

Times are epoch seconds (naive log time treated as UTC). IDs are text. Outputs are sorted and written with
fixed row-group sizes so two runs produce identical files.
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROW_GROUP = 500_000
TIDS = [f"E{i}" for i in range(1, 30)]


def write_parquet(tbl: pa.Table, path) -> None:
    pq.write_table(tbl, path, row_group_size=ROW_GROUP, compression="zstd")


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _events(events_path) -> str:
    return f"read_parquet({_q(str(events_path))})"


def _node_case(adapter) -> str:
    whens = " ".join(f"WHEN {_q(t)} THEN regexp_extract(body, {_q(rx)}, 1)" for t, rx in adapter.node_templates.items())
    return f"CASE template_id {whens} END"


def session_query(adapter, events_path, cfg, horizon_s: int | None = None, block_filter_sql: str | None = None) -> str:
    """SQL for block_sessions. With horizon_s, only events with ts <= alloc_ts + horizon_s are used
    ("session so far"); confirmations after the horizon are ignored too."""
    ev = _events(events_path)
    cv = ", ".join(f"count(*) FILTER (WHERE template_id = {_q(t)})" for t in TIDS)
    hz = "" if horizon_s is None else f"AND eb.ts <= a.alloc_ts + {int(horizon_s)}"
    bf = "" if not block_filter_sql else f"WHERE block_id IN ({block_filter_sql})"
    conf_rx = adapter.node_templates[adapter.confirm_template]
    return f"""
    WITH eb AS (
        SELECT line_no, ts, template_id, body, unnest(block_ids) AS block_id FROM {ev}
    ),
    eb2 AS (SELECT * FROM eb {bf}),
    a AS (
        SELECT block_id, min(ts) AS alloc_ts FROM eb2 WHERE template_id = {_q(adapter.alloc_template)} GROUP BY block_id
    ),
    s AS (
        SELECT eb.block_id, min(eb.ts) AS first_ts, max(eb.ts) AS last_ts, count(*) AS n_events,
               list(eb.template_id ORDER BY eb.line_no) AS template_sequence,
               list_value({cv})::INTEGER[] AS count_vector
        FROM eb2 eb JOIN a USING (block_id)
        WHERE TRUE {hz}
        GROUP BY eb.block_id
    ),
    c0 AS (
        SELECT eb.block_id, regexp_extract(eb.body, {_q(conf_rx)}, 1) AS node, min(eb.ts) AS t, min(eb.line_no) AS first_line
        FROM eb2 eb JOIN a USING (block_id)
        WHERE eb.template_id = {_q(adapter.confirm_template)} {hz}
        GROUP BY 1, 2
    ),
    c AS (
        SELECT c0.block_id, list(c0.node ORDER BY c0.first_line) AS replica_nodes,
               list(c0.t - a.alloc_ts ORDER BY c0.first_line) AS confirm_lag_s
        FROM c0 JOIN a USING (block_id) WHERE c0.node <> '' GROUP BY c0.block_id
    )
    SELECT s.block_id, a.alloc_ts, s.first_ts, s.last_ts, s.n_events, s.template_sequence, s.count_vector,
           coalesce(c.replica_nodes, []::VARCHAR[]) AS replica_nodes,
           coalesce(c.confirm_lag_s, []::BIGINT[]) AS confirm_lag_s,
           CASE WHEN a.alloc_ts < {cfg.train_end} THEN 'train'
                WHEN a.alloc_ts < {cfg.valid_end} THEN 'validation' ELSE 'test' END AS split
    FROM s JOIN a USING (block_id) LEFT JOIN c USING (block_id)
    ORDER BY s.block_id
    """


def build_sessions(con, adapter, events_path, cfg, horizon_s=None, block_filter_sql=None) -> pa.Table:
    return con.sql(session_query(adapter, events_path, cfg, horizon_s, block_filter_sql)).fetch_arrow_table()


def session_so_far(con, adapter, events_path, cfg, horizon_s: int, block_filter_sql: str | None = None) -> pa.Table:
    """Block sessions built only from events with ts <= alloc_ts + horizon_s (same schema as block_sessions)."""
    return build_sessions(con, adapter, events_path, cfg, horizon_s, block_filter_sql)


def _bin_seconds(spec: str) -> int:
    spec = spec.strip().lower()
    if spec.endswith("min"):
        return int(spec[:-3]) * 60
    if spec.endswith("s"):
        return int(spec[:-1])
    raise ValueError(f"bad window spec {spec}")


def build_node_windows(con, adapter, events_path, cfg) -> pa.Table:
    """One row per DataNode per bin. Bins by event time (causal: a bin is fully known at its end).
    n_blocks = distinct blocks with a NameNode line naming the node (E26/E23/E28) in the bin;
    n_confirms = first confirmations (E26) of a replica on the node that arrived in the bin;
    late_confirm_share / median_confirm_lag_s over those confirmations (lag = confirm ts - alloc ts).
    Idle bins are emitted with zeros."""
    ev = _events(events_path)
    w = _bin_seconds(cfg.params["node_window"])
    late = int(cfg.params["late_confirm_s"])
    tlist = ", ".join(_q(t) for t in adapter.node_templates)
    sql = f"""
    WITH ne AS (
        SELECT ts, line_no, template_id, unnest(block_ids) AS block_id, {_node_case(adapter)} AS node
        FROM {ev} WHERE template_id IN ({tlist})
    ),
    a AS (SELECT unnest(block_ids) AS block_id, min(ts) AS alloc_ts FROM {ev}
          WHERE template_id = {_q(adapter.alloc_template)} GROUP BY 1),
    conf AS (
        SELECT ne.node, min(ne.ts) AS t, min(ne.ts) - any_value(a.alloc_ts) AS lag
        FROM ne JOIN a USING (block_id)
        WHERE ne.template_id = {_q(adapter.confirm_template)} AND ne.node <> ''
        GROUP BY ne.block_id, ne.node
    ),
    nb AS (SELECT node, (ts // {w}) * {w} AS window_start, count(DISTINCT block_id) AS n_blocks
           FROM ne WHERE node <> '' GROUP BY 1, 2),
    nc AS (SELECT node, (t // {w}) * {w} AS window_start, count(*) AS n_confirms,
                  avg(CASE WHEN lag > {late} THEN 1.0 ELSE 0.0 END) AS late_confirm_share,
                  median(lag)::DOUBLE AS median_confirm_lag_s
           FROM conf GROUP BY 1, 2),
    bounds AS (SELECT (min(ts) // {w}) * {w} AS lo, (max(ts) // {w}) * {w} AS hi FROM {ev}),
    grid AS (
        SELECT n.node, r.range AS window_start
        FROM (SELECT DISTINCT node FROM ne WHERE node <> '') n,
             bounds, range(bounds.lo, bounds.hi + {w}, {w}) r
    )
    SELECT g.node, g.window_start,
           coalesce(nb.n_blocks, 0) AS n_blocks,
           coalesce(nc.n_confirms, 0) AS n_confirms,
           coalesce(nc.late_confirm_share, 0.0) AS late_confirm_share,
           coalesce(nc.median_confirm_lag_s, 0.0) AS median_confirm_lag_s
    FROM grid g LEFT JOIN nb USING (node, window_start) LEFT JOIN nc USING (node, window_start)
    ORDER BY g.node, g.window_start
    """
    return con.sql(sql).fetch_arrow_table()


def build_cluster_windows(con, adapter, events_path, cfg) -> tuple[pa.Table, dict]:
    """One row per minute: volume, allocations, delete share and the deletion-burst flag.
    Burst threshold = median + k * 1.4826 * MAD of lines/minute over TRAIN minutes only."""
    ev = _events(events_path)
    dl = ", ".join(_q(t) for t in adapter.delete_templates)
    sql = f"""
    WITH m AS (
        SELECT (ts // 60) * 60 AS minute, count(*) AS n_lines,
               count(*) FILTER (WHERE template_id = {_q(adapter.alloc_template)}) AS n_blocks_allocated,
               count(*) FILTER (WHERE template_id IN ({dl})) AS n_delete
        FROM {ev} GROUP BY 1
    ),
    bounds AS (SELECT min(minute) AS lo, max(minute) AS hi FROM m),
    grid AS (SELECT r.range AS minute FROM bounds, range(bounds.lo, bounds.hi + 60, 60) r)
    SELECT g.minute, coalesce(m.n_lines, 0) AS n_lines, coalesce(m.n_blocks_allocated, 0) AS n_blocks_allocated,
           CASE WHEN coalesce(m.n_lines, 0) = 0 THEN 0.0 ELSE m.n_delete / m.n_lines END AS delete_share
    FROM grid g LEFT JOIN m USING (minute) ORDER BY g.minute
    """
    t = con.sql(sql).fetch_arrow_table()
    minute = t["minute"].to_numpy()
    n = t["n_lines"].to_numpy().astype(float)
    tr = n[minute < cfg.train_end]
    med = float(np.median(tr))
    mad = float(np.median(np.abs(tr - med)))
    thr = med + float(cfg.params["burst_mad_k"]) * 1.4826 * mad
    burst = (n > thr) & (t["delete_share"].to_numpy() >= float(cfg.params["burst_min_delete_share"]))
    t = t.append_column("is_deletion_burst", pa.array(burst, pa.bool_()))
    info = {"train_minutes": int(len(tr)), "median_lines_per_min": med, "mad": mad, "threshold_lines_per_min": round(thr, 1),
            "burst_minutes": int(burst.sum()),
            "high_volume_minutes_not_delete_dominated": int(((n > thr) & ~burst).sum())}
    return t, info


def build_labels(con, adapter, events_path, sessions_path, labels_tbl: pa.Table) -> tuple[pa.Table, dict]:
    """labels: block_id, label, type, reveal_ts. reveal_ts = first anomaly-only event of the block; if none,
    the trace end (incomplete writes and the few other anomalies without an indicator event). Null for normal."""
    ev = _events(events_path)
    ind = ", ".join(_q(t) for t in adapter.anomaly_only_templates)
    con.register("lab_in", labels_tbl)
    sql = f"""
    WITH fi AS (
        SELECT block_id, min(ts) AS first_ind FROM (SELECT ts, template_id, unnest(block_ids) AS block_id FROM {ev})
        WHERE template_id IN ({ind}) GROUP BY 1
    ),
    s AS (SELECT block_id, last_ts, count_vector FROM read_parquet({_q(str(sessions_path))}))
    SELECT l.block_id, l.label::TINYINT AS label, l.type::SMALLINT AS type,
           CASE WHEN l.label = 1 THEN coalesce(fi.first_ind, s.last_ts) END AS reveal_ts,
           CASE WHEN l.label = 0 THEN 'normal'
                WHEN fi.first_ind IS NOT NULL THEN 'anomaly_only_event'
                WHEN least(s.count_vector[9], s.count_vector[11], s.count_vector[26]) < 3 THEN 'trace_end_incomplete_write'
                ELSE 'trace_end_other' END AS reveal_method,
           s.block_id IS NULL AS missing_session
    FROM lab_in l LEFT JOIN fi USING (block_id) LEFT JOIN s USING (block_id)
    ORDER BY l.block_id
    """
    full = con.sql(sql).fetch_arrow_table()
    con.unregister("lab_in")
    methods = dict(zip(*np.unique(full["reveal_method"].to_numpy(zero_copy_only=False), return_counts=True)))
    info = {"reveal_method_counts": {str(k): int(v) for k, v in methods.items()},
            "anomalous_with_reveal_ts": int(pc_count(full, "label", 1, "reveal_ts")),
            "labels_without_session": int(sum(full["missing_session"].to_pylist()))}
    out = full.select(["block_id", "label", "type", "reveal_ts"])
    return out, info


def pc_count(tbl, label_col, label_val, notnull_col) -> int:
    lab = tbl[label_col].to_numpy()
    nn = ~tbl[notnull_col].is_null().to_numpy(zero_copy_only=False)
    return int(((lab == label_val) & nn).sum())
