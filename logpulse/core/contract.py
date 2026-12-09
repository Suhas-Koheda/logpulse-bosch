"""Canonical contract tables, built from a raw file + profile. Core code reads only these.

  events        event_id, seq, ts, template_id, severity_raw, component, params, body
                (seq = global line order; added so events in the same second keep their order)
  entities      entity_id, entity_type, start_ts, end_ts, split
  event_entity  event_id, entity_id               (many to many)
  templates.json   template_id, text, description, train_cluster_size
Line-level label times (if the label source is a line field) are written to the LABELS folder, never here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ingest, storage
from .paths import canonical_dir, labels_dir
from .templating import Templater

ROW_GROUP = 500_000


def _write(tbl, path):
    pq.write_table(tbl, path, row_group_size=ROW_GROUP, compression="zstd")


def build(raw_path, prof, log=print) -> dict:
    out = canonical_dir(prof["dataset"])
    out.mkdir(parents=True, exist_ok=True)
    ldir = labels_dir(prof["dataset"])
    ldir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parsed, rejects, n_read = ingest.parse_file(raw_path, prof)
    parse_rate = parsed.num_rows / max(1, n_read)
    log(
        f"parsed {parsed.num_rows:,} of {n_read:,} lines in {time.time() - t0:.0f}s (rejects {len(rejects):,}; parse rate {parse_rate:.1%})"
    )
    q = {
        "lines_read": n_read,
        "parsed": parsed.num_rows,
        "rejects": len(rejects),
        "parse_rate": round(parse_rate, 6),
        "parser_version": ingest.PARSER_VERSION,
    }
    if rejects:
        import collections

        q["rejects_by_reason"] = dict(collections.Counter(r for _, r, _ in rejects))
    min_parse_rate = float(prof.get("min_parse_rate", 0.99))
    parse_failed = parse_rate < min_parse_rate
    max_reject_rows = int(prof.get("reject_sample_limit", 1000)) if parse_failed else len(rejects)
    with open(out / "rejects.tsv", "w") as f:
        f.write("line_no\treason\traw\n")
        for ln, r, s in rejects[:max_reject_rows]:
            f.write(f"{ln}\t{r}\t{s.replace(chr(9), ' ')}\n")
    q["reject_samples_written"] = min(len(rejects), max_reject_rows)
    q["rejects_omitted"] = max(0, len(rejects) - max_reject_rows)

    if parse_failed:
        q["error"] = (
            f"profile matched only {parse_rate:.1%} of input lines; minimum is {min_parse_rate:.1%}. "
            "Check that the selected path is the expected raw log and inspect rejects.tsv."
        )
        (out / "build_quality.json").write_text(json.dumps(q, indent=2))
        raise ValueError(q["error"])

    # ---- line-level labels go to the labels folder only
    lab_col = parsed["labelled"]
    if prof["label_source"]["type"] == "line_field":
        lab_mask = pc.fill_null(lab_col, False)
        lt = parsed.filter(lab_mask).select(["ts", "keys"])
        flat = pa.table(
            {"key": pc.list_flatten(lt["keys"]), "ts": pc.take(lt["ts"], pc.list_parent_indices(lt["keys"]))}
        )
        _write(flat, ldir / "label_times.parquet")
        q["labelled_lines"] = flat.num_rows
        if prof.get("exclude_labelled_lines"):
            parsed = parsed.filter(pc.invert(lab_mask))
            q["events_after_excluding_labelled_lines"] = parsed.num_rows
    parsed = parsed.drop_columns(["labelled"])

    # ---- templates: mine on the first part of the training period only (template_mining_fraction), so that
    # vocabulary first seen late in training appears as UNSEEN inside training and the model can learn what it means
    t0 = time.time()
    t_lo = pc.min(parsed["ts"]).as_py()
    frac = float(prof.get("template_mining_fraction", 1.0))
    mine_end = int(t_lo + frac * (prof["split_epoch"]["train_end"] - t_lo))
    q["template_mining_end_ts"] = mine_end
    tr = parsed.filter(pc.less(parsed["ts"], mine_end))
    vc = pc.value_counts(tr["mask_key"])
    train_counts = dict(zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist(), strict=False))
    templater = Templater(sim_th=float(prof.get("drain_sim_th", 0.9))).fit(train_counts)
    uniq = pc.unique(parsed["mask_key"])
    tids = pa.array([templater.assign(k) for k in uniq.to_pylist()], pa.string())
    template_id = pc.take(tids, pc.index_in(parsed["mask_key"], value_set=uniq))
    templates = templater.templates()
    log(
        f"templates: {len(templates)} mined from {len(train_counts):,} unique train keys; "
        f"{len(uniq):,} unique keys overall, in {time.time() - t0:.0f}s"
    )
    q["templates"] = len(templates)
    q["unique_mask_keys_train"] = len(train_counts)
    q["unique_mask_keys_all"] = len(uniq)

    # ---- events
    prefix = f"{prof['dataset']}:{Path(raw_path).name}:"
    eid = pc.binary_join_element_wise(
        pa.array([prefix] * parsed.num_rows, pa.string()), pc.cast(parsed["line_no"], pa.string()), ""
    )
    events = pa.table(
        {
            "event_id": eid,
            "seq": parsed["line_no"],
            "ts": parsed["ts"],
            "template_id": template_id,
            "severity_raw": parsed["severity_raw"],
            "component": parsed["component"],
            "params": parsed["params"],
            "body": parsed["body"],
        }
    )
    _write(events, out / "events.parquet")
    q["events"] = events.num_rows
    q["unseen_events"] = int(pc.sum(pc.equal(template_id, "__unseen__")).as_py() or 0)

    # ---- entities + event_entity
    g = prof["grouping"]
    idx = pc.list_parent_indices(parsed["keys"])
    keys = pc.list_flatten(parsed["keys"])
    ee = pa.table({"event_id": pc.take(eid, idx), "key": keys, "ts": pc.take(parsed["ts"], idx)})
    con = storage.connect()
    con.register("ee", ee)
    s = prof["split_epoch"]
    if g["mode"] == "session":
        con.execute("CREATE TABLE ee2 AS SELECT event_id, key AS entity_id, ts FROM ee")
    else:
        w = int(g["window_s"])
        con.execute(
            f"CREATE TABLE ee2 AS SELECT event_id, key || '@' || CAST((ts // {w}) * {w} AS VARCHAR) AS entity_id, key, (ts // {w}) * {w} AS wstart, ts FROM ee"
        )
    ent_sql = (
        "SELECT entity_id, min(ts) AS start_ts, max(ts) AS end_ts FROM ee2 GROUP BY 1"
        if g["mode"] == "session"
        else f"SELECT entity_id, any_value(key) AS entity_key, min(wstart) AS start_ts, min(wstart) + {int(g['window_s'])} AS end_ts FROM ee2 GROUP BY 1"
    )
    entities = con.sql(f"""
        SELECT entity_id, '{g["entity_type"]}' AS entity_type, start_ts, end_ts,
               CASE WHEN start_ts < {s["train_end"]} THEN 'train' WHEN start_ts < {s["valid_end"]} THEN 'validation' ELSE 'test' END AS split
               {", entity_key" if g["mode"] == "window" else ""}
        FROM ({ent_sql}) ORDER BY entity_id""").to_arrow_table()
    if g["mode"] == "session":
        entities = entities.append_column("entity_key", entities["entity_id"])
    _write(entities, out / "entities.parquet")
    _write(con.sql("SELECT event_id, entity_id FROM ee2").to_arrow_table(), out / "event_entity.parquet")
    q["entities"] = entities.num_rows
    q["entities_per_split"] = dict(con.execute("SELECT split, count(*) FROM entities GROUP BY 1 ORDER BY 1").fetchall())
    q["event_entity_rows"] = ee.num_rows

    (out / "templates.json").write_text(json.dumps(templates, indent=1))
    templater.save(out / "templater.pkl")
    (out / "build_quality.json").write_text(json.dumps(q, indent=2))
    return q
