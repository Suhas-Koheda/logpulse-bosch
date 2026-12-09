"""Profile-driven parsing: raw log file -> parsed lines (parallel, chunked by byte range, deterministic).

Reuses the Day 1 chunking scheme. Everything source-specific (line regex, timestamp format, grouping key,
label field, extra masks) comes from the profile. Masking turns a message into a template key for Drain3 and
collects the masked values as params.
"""

from __future__ import annotations

import calendar
import os
import re
import time
from multiprocessing import Pool

import pyarrow as pa

PARSER_VERSION = "2.0.0"

GENERIC_MASKS = [
    ("PATH", r"(?:/[^\s/,;'\"()\[\]]+)+/?"),
    ("IP", r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"),
    ("HEX", r"\b0x[0-9a-fA-F]+\b"),
    ("UUID", r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    ("NUM", r"[^\s=:,;()\[\]{}<>'\"]*\d[^\s=:,;()\[\]{}<>'\"]*"),
]

_W = {}  # per-worker state


def _compile(prof):
    lf = prof["line_format"]
    masks = [(m["name"], m["regex"]) for m in prof.get("masks", [])] + GENERIC_MASKS
    combined = re.compile("|".join(f"(?P<m{i}>{rx})" for i, (_, rx) in enumerate(masks)))
    names = [n for n, _ in masks]
    g = prof["grouping"]
    key_rx = re.compile(g["key"]["regex"]) if g["key"]["source"] == "body" else None
    return {
        "line": re.compile(lf["regex"]),
        "ts": lf["timestamp"],
        "sev": lf.get("severity_field", "severity"),
        "comp": lf.get("component_field", "component"),
        "body": lf.get("body_field", "body"),
        "mask": combined,
        "mask_names": names,
        "key_rx": key_rx,
        "key_field": g["key"].get("field"),
        "label": prof["label_source"].get("field") if prof["label_source"]["type"] == "line_field" else None,
        "neg": set(prof["label_source"].get("negative_values", [])),
        "excl": bool(prof.get("exclude_labelled_lines")),
    }


def _init(prof):
    _W.clear()
    _W.update(_compile(prof))


def mask_message(msg: str, c=None):
    c = c or _W
    params = []
    names = c["mask_names"]

    def sub(m):
        params.append(m.group(0))
        return f"<{names[int(m.lastgroup[1:])]}>"

    key = c["mask"].sub(sub, msg).strip()
    return (" ".join(key.split()) or "<EMPTY>"), params


def _ts(gd, spec, cache):
    raw = " ".join(gd[f] for f in spec["fields"])
    v = cache.get(raw)
    if v is None:
        try:
            v = int(raw) if spec["format"] == "epoch" else calendar.timegm(time.strptime(raw, spec["format"]))
        except (ValueError, TypeError):
            v = -1
        cache[raw] = v
    return v


def parse_chunk(task):
    path, start, end = task
    c = _W
    cache = {}
    cols = {
        k: []
        for k in ["local_line", "ts", "severity_raw", "component", "body", "mask_key", "params", "keys", "labelled"]
    }
    rejects = []
    n = 0
    with open(path, "rb") as f:
        if start != 0:
            f.seek(start - 1)
            f.readline()
        pos = f.tell()
        while pos <= end:
            raw = f.readline()
            if not raw:
                break
            pos += len(raw)
            i = n
            n += 1
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            m = c["line"].match(line)
            if not m:
                rejects.append((i, "line_regex_no_match", line[:500]))
                continue
            gd = m.groupdict(default="")
            ts = _ts(gd, c["ts"], cache)
            if ts < 0:
                rejects.append((i, "bad_timestamp", line[:500]))
                continue
            labelled = None
            if c["label"]:
                labelled = gd.get(c["label"], "") not in c["neg"]
            body = gd.get(c["body"], "") or ""
            if c["key_rx"] is not None:
                keys = list(dict.fromkeys(c["key_rx"].findall(body)))
            else:
                k = gd.get(c["key_field"], "")
                keys = [k] if k else []
            if not keys:
                rejects.append((i, "no_entity_key", line[:500]))
                continue
            mk, params = mask_message(body, c)
            cols["local_line"].append(i)
            cols["ts"].append(ts)
            cols["severity_raw"].append(gd.get(c["sev"], ""))
            cols["component"].append(gd.get(c["comp"], ""))
            cols["body"].append(body)
            cols["mask_key"].append(mk)
            cols["params"].append(params)
            cols["keys"].append(keys)
            cols["labelled"].append(labelled)
    tbl = pa.table(
        {
            "local_line": pa.array(cols["local_line"], pa.int64()),
            "ts": pa.array(cols["ts"], pa.int64()),
            "severity_raw": pa.array(cols["severity_raw"], pa.string()),
            "component": pa.array(cols["component"], pa.string()),
            "body": pa.array(cols["body"], pa.string()),
            "mask_key": pa.array(cols["mask_key"], pa.string()),
            "params": pa.array(cols["params"], pa.list_(pa.string())),
            "keys": pa.array(cols["keys"], pa.list_(pa.string())),
            "labelled": pa.array(cols["labelled"], pa.bool_()),
        }
    )
    return tbl, rejects, n


def parse_file(path, prof):
    """Returns (parsed table with global line_no, rejects list, lines_read)."""
    import pyarrow.compute as pc

    size = os.path.getsize(path)
    n = int(prof.get("n_chunks", 48))
    bounds = [size * k // n for k in range(n + 1)]
    tasks = [(str(path), bounds[k], bounds[k + 1] - 1 if k < n - 1 else size) for k in range(n)]
    with Pool(int(prof.get("n_workers", 12)), initializer=_init, initargs=(prof,)) as pool:
        res = pool.map(parse_chunk, tasks, chunksize=1)
    parts, rejects, base = [], [], 0
    for tbl, rej, cnt in res:
        tbl = tbl.append_column("line_no", pc.add(tbl["local_line"], base + 1)).drop_columns(["local_line"])
        parts.append(tbl)
        rejects.extend((base + i + 1, r, s) for i, r, s in rej)
        base += cnt
    return pa.concat_tables(parts), rejects, base
