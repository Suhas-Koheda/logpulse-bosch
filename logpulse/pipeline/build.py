"""One command builds every contract table from the raw log:  logpulse build [--source hdfs_v1]

Outputs (data/contract/<source>/): events.parquet, block_sessions.parquet, node_windows.parquet,
cluster_windows.parquet, template_catalog.json, rejects.csv, quality_report.{json,md}, build_log.json
Labels (kept apart): data/labels/<source>/labels.parquet
"""
from __future__ import annotations

import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .. import config as cfgmod
from ..adapters import get_adapter
from ..adapters.base import EVENTS_SCHEMA, write_json
from . import tables as T


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_events(adapter, out_path: Path, rejects_path: Path, n_workers: int) -> dict:
    tasks = adapter.chunk_tasks()
    init, initargs = adapter.worker_init()
    with Pool(n_workers, initializer=init, initargs=initargs) as pool:
        results = pool.map(adapter.parse_chunk, tasks, chunksize=1)  # map keeps chunk order
    prefix = adapter.event_id_prefix()
    parts, rejects, base = [], [], 0
    for tbl, rej, n in results:
        line_no = pc.add(tbl["local_line"], base + 1)
        eid = pc.binary_join_element_wise(pa.array([prefix] * len(tbl), pa.string()) if len(tbl) else pa.array([], pa.string()),
                                          pc.cast(line_no, pa.string()), "")
        tbl = tbl.drop_columns(["local_line"]).append_column("line_no", line_no).append_column("event_id", eid)
        parts.append(tbl.select(EVENTS_SCHEMA.names).cast(EVENTS_SCHEMA))
        rejects.extend((base + i + 1, reason, raw) for i, reason, raw in rej)
        base += n
    events = pa.concat_tables(parts)
    T.write_parquet(events, out_path)
    pd.DataFrame(rejects, columns=["line_no", "reason", "raw"]).to_csv(rejects_path, index=False)
    return {"lines_read": base, "events": events.num_rows, "rejects": len(rejects),
            "rejects_by_reason": dict(pd.Series([r[1] for r in rejects], dtype=str).value_counts().sort_index()),
            "lines_without_block_id": int(pc.sum(pc.equal(pc.list_value_length(events["block_ids"]), 0)).as_py() or 0),
            "lines_with_multiple_blocks": int(pc.sum(pc.greater(pc.list_value_length(events["block_ids"]), 1)).as_py() or 0),
            "lines_with_decode_replacement": int(pc.sum(pc.match_substring(events["body"], "�")).as_py() or 0)}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(source: str = "hdfs_v1") -> dict:
    cfg = cfgmod.load()
    adapter = get_adapter(cfg, source)
    out = cfg.contract_dir(source)
    out.mkdir(parents=True, exist_ok=True)
    lab_path = cfg.labels_path(source)
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    timings, q = {}, {"source": source, "contract_version": 1, "split": cfg.split_dict()}

    t0 = time.time()
    _log(f"parsing {adapter.log_path} ({adapter.log_path.stat().st_size / 1e9:.2f} GB)")
    ev_path = out / "events.parquet"
    q["parse"] = parse_events(adapter, ev_path, out / "rejects.csv", int(adapter.scfg.get("n_workers", 12)))
    q["parse"]["parse_rate"] = q["parse"]["events"] / max(q["parse"]["lines_read"], 1)
    timings["parse_s"] = round(time.time() - t0, 1)
    _log(f"events: {q['parse']['events']:,} rows, rejects: {q['parse']['rejects']:,}")

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    q["template_counts"] = {r[0]: r[1] for r in con.execute(
        f"SELECT template_id, count(*) FROM read_parquet('{ev_path}') GROUP BY 1 ORDER BY CAST(substr(template_id, 2) AS INT)").fetchall()}
    q["severity_counts"] = dict(con.execute(f"SELECT severity_raw, count(*) FROM read_parquet('{ev_path}') GROUP BY 1 ORDER BY 1").fetchall())
    span = con.execute(f"SELECT min(ts), max(ts) FROM read_parquet('{ev_path}')").fetchall()[0]
    q["time_span"] = {"first_ts": span[0], "last_ts": span[1], "hours": round((span[1] - span[0]) / 3600, 2)}

    t0 = time.time()
    _log("building block_sessions")
    sess = T.build_sessions(con, adapter, ev_path, cfg)
    sess_path = out / "block_sessions.parquet"
    T.write_parquet(sess, sess_path)
    timings["sessions_s"] = round(time.time() - t0, 1)
    split_counts = pd.Series(sess["split"].to_pylist()).value_counts().to_dict()
    n_alloc = con.execute(f"SELECT count(*) FROM read_parquet('{ev_path}') WHERE template_id = '{adapter.alloc_template}'").fetchall()[0][0]
    q["sessions"] = {"blocks": sess.num_rows, "alloc_events": n_alloc,
                     "blocks_with_replica_nodes": int(sum(1 for x in sess["replica_nodes"].to_pylist() if x)),
                     "blocks_per_split": {k: int(v) for k, v in sorted(split_counts.items())}}
    _log(f"block_sessions: {sess.num_rows:,}")

    t0 = time.time()
    _log("building node_windows and cluster_windows")
    nw = T.build_node_windows(con, adapter, ev_path, cfg)
    T.write_parquet(nw, out / "node_windows.parquet")
    cw, burst_info = T.build_cluster_windows(con, adapter, ev_path, cfg)
    T.write_parquet(cw, out / "cluster_windows.parquet")
    timings["windows_s"] = round(time.time() - t0, 1)
    nodes = con.execute(f"SELECT count(DISTINCT node), count(DISTINCT window_start) FROM read_parquet('{out / 'node_windows.parquet'}')").fetchall()[0]
    q["node_windows"] = {"rows": nw.num_rows, "nodes": nodes[0], "bins": nodes[1], "bin": cfg.params["node_window"]}
    q["cluster_windows"] = {"rows": cw.num_rows, **burst_info}

    t0 = time.time()
    _log("building labels (kept apart)")
    lab, lab_info = T.build_labels(con, adapter, ev_path, sess_path, adapter.load_labels())
    T.write_parquet(lab, lab_path)
    timings["labels_s"] = round(time.time() - t0, 1)
    an = con.execute(f"""SELECT s.split, count(*), sum(l.label) FROM read_parquet('{sess_path}') s
                     JOIN read_parquet('{lab_path}') l USING (block_id) GROUP BY 1 ORDER BY 1""").fetchall()
    q["labels"] = {"blocks": lab.num_rows, "anomalous": int(pc.sum(lab["label"]).as_py()), **lab_info,
                   "per_split": {s: {"blocks": int(n), "anomalous": int(a), "rate": round(a / n, 4)} for s, n, a in an},
                   "path": str(lab_path.relative_to(cfgmod.ROOT))}

    catalog_rows = adapter.catalog["templates"]
    write_json(out / "template_catalog.json", catalog_rows)

    exp = cfg.params["expected_ids"]
    q["checks"] = {
        "lines_match_eda": {"expected": exp["lines"], "got": q["parse"]["events"], "ok": q["parse"]["events"] == exp["lines"]},
        "blocks_match_eda": {"expected": exp["blocks"], "got": sess.num_rows, "ok": sess.num_rows == exp["blocks"]},
        "anomalous_match_eda": {"expected": exp["anomalous"], "got": q["labels"]["anomalous"], "ok": q["labels"]["anomalous"] == exp["anomalous"]},
        "one_alloc_per_block": {"ok": n_alloc == sess.num_rows},
        "every_label_has_session": {"ok": lab_info["labels_without_session"] == 0},
        "every_anomaly_has_reveal_ts": {"ok": lab_info["anomalous_with_reveal_ts"] == q["labels"]["anomalous"]},
        "all_templates_in_catalog": {"ok": set(q["template_counts"]) <= {t["template_id"] for t in catalog_rows}},
    }
    q["all_checks_ok"] = all(v["ok"] for v in q["checks"].values())
    write_json(out / "quality_report.json", q)
    (out / "quality_report.md").write_text(render_quality_md(q))

    files = sorted([p for p in out.iterdir() if p.name != "build_log.json"] + [lab_path])
    write_json(out / "build_log.json", {"timings_s": timings,
                                        "sha256": {str(p.relative_to(cfgmod.ROOT)): _sha(p) for p in files}})
    _log(f"done. checks ok: {q['all_checks_ok']}  timings: {timings}")
    return q


def render_quality_md(q: dict) -> str:
    p = q["parse"]
    L = [f"# Data-quality report: {q['source']} (contract v{q['contract_version']})", "",
         "## Parse", "",
         f"- Lines read: {p['lines_read']:,}",
         f"- Events kept: {p['events']:,} (parse rate {100 * p['parse_rate']:.4f}%)",
         f"- Rejects: {p['rejects']:,}" + (f" by reason: {p['rejects_by_reason']}" if p["rejects"] else " (rejects.csv has only the header)"),
         f"- Lines without a block ID: {p['lines_without_block_id']:,}",
         f"- Lines naming more than one distinct block: {p['lines_with_multiple_blocks']:,}",
         f"- Lines with undecodable bytes: {p['lines_with_decode_replacement']:,}",
         f"- Time span: {q['time_span']['hours']} h",
         f"- Severity: {q['severity_counts']}", "",
         "## Template counts", "", "| template | lines |", "|---|---:|"]
    L += [f"| {k} | {v:,} |" for k, v in q["template_counts"].items()]
    s, l, c = q["sessions"], q["labels"], q["cluster_windows"]
    L += ["", "## Sessions and split", "",
          f"- Blocks: {s['blocks']:,}; allocation events: {s['alloc_events']:,}; blocks with ≥1 confirmed replica node: {s['blocks_with_replica_nodes']:,}",
          f"- Split cut-offs: train < {q['split']['train_end']} ≤ validation < {q['split']['valid_end']} ≤ test", "",
          "| split | blocks | anomalous | rate |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['blocks']:,} | {v['anomalous']:,} | {100 * v['rate']:.2f}% |" for k, v in l["per_split"].items()]
    L += ["", "## Labels (separate file, evaluation only)", "",
          f"- Anomalous blocks: {l['anomalous']:,}; with reveal_ts: {l['anomalous_with_reveal_ts']:,}",
          f"- reveal_ts method: {l['reveal_method_counts']}", "",
          "## Windows", "",
          f"- node_windows: {q['node_windows']['rows']:,} rows = {q['node_windows']['nodes']} nodes x {q['node_windows']['bins']} bins of {q['node_windows']['bin']}",
          f"- cluster_windows: {c['rows']:,} minutes; deletion-burst threshold {c['threshold_lines_per_min']:,} lines/min "
          f"(train median {c['median_lines_per_min']:,.0f} + {c['mad']:,.0f} MAD x k); burst minutes: {c['burst_minutes']}; "
          f"high-volume minutes not delete-dominated: {c['high_volume_minutes_not_delete_dominated']}", "",
          "## Checks", "", "| check | result |", "|---|---|"]
    for k, v in q["checks"].items():
        extra = f" (expected {v['expected']:,}, got {v['got']:,})" if "expected" in v else ""
        L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'}{extra} |")
    return "\n".join(L) + "\n"
