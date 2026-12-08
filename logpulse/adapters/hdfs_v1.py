"""HDFS_v1 adapter: raw HDFS.log -> events contract rows.

Parsing logic reused from the EDA (eda/hdfs/scripts/01_parse.py), which reproduced loghub's
Event_occurrence_matrix for 100% of blocks:
  * line = "<yymmdd> <hhmmss> <thread> <LEVEL> <component>: <content>"
  * template = first loghub template (E1..E29 in order) whose literal fragments occur in order
  * block ids = every blk_<n> in the content (distinct, in order)
New here: template parameters (the [*] parts) are extracted with a capture-group version of the same regex,
and malformed lines go to a rejects list instead of being kept.
"""
from __future__ import annotations

import calendar
import os
import re
import time

import pyarrow as pa
import pandas as pd

from .base import Adapter

BLK_RE = re.compile(r"blk_-?\d+")
LEVELS = {"INFO", "WARN", "ERROR", "FATAL", "DEBUG", "TRACE"}

_TEMPLATES = None  # per-worker cache: [(template_id, first_literal, detect_rx, extract_rx)]


def _compile(catalog_templates):
    out = []
    for t in catalog_templates:
        lits = [p for p in t["text"].replace("[*]", "<*>").split("<*>") if p.strip()]
        detect = re.compile(".*?".join(re.escape(p) for p in lits), re.S)
        extract = re.compile("(.*?)" + "(.*?)".join(re.escape(p) for p in lits) + "(.*)", re.S)
        out.append((t["template_id"], lits[0], detect, extract))
    return out


def _init_worker(catalog_templates):
    global _TEMPLATES
    _TEMPLATES = _compile(catalog_templates)


def _match(content):
    for eid, first, detect, extract in _TEMPLATES:
        if first in content and detect.search(content):
            m = extract.match(content)
            params = [g.strip() for g in m.groups() if g.strip()] if m else []
            return eid, params
    return None, None


class HdfsV1Adapter(Adapter):
    name = "hdfs_v1"
    alloc_template = "E22"
    confirm_template = "E26"
    # node identity from NameNode lines only (E5 IPs are the upstream sender, not the receiving node)
    node_templates = {
        "E26": r"blockMap updated: ([0-9.]+):",
        "E23": r"invalidSet of ([0-9.]+):",
        "E28": r" on ([0-9.]+):[0-9]+ size",
    }
    delete_templates = ["E21", "E23"]
    # templates (almost) never seen in normal blocks; used ONLY to time labels.reveal_ts (from the EDA)
    anomaly_only_templates = ["E1", "E7", "E8", "E10", "E12", "E13", "E14", "E15", "E17",
                              "E19", "E20", "E24", "E27", "E28", "E29"]

    def __init__(self, cfg, source_cfg):
        super().__init__(cfg, source_cfg)
        self.log_path = cfg.path("sources", self.name, "log")

    def event_id_prefix(self) -> str:
        return f"{self.name}:{self.log_path.name}:"

    def chunk_tasks(self):
        size = os.path.getsize(self.log_path)
        n = int(self.scfg.get("n_chunks", 48))
        bounds = [size * k // n for k in range(n + 1)]
        # chunk k owns lines whose start offset is in [bounds[k], bounds[k+1]) (same scheme as the EDA)
        return [(str(self.log_path), bounds[k], bounds[k + 1] - 1 if k < n - 1 else size) for k in range(n)]

    def worker_init(self):
        return _init_worker, (self.catalog["templates"],)

    @staticmethod
    def parse_chunk(task):
        path, start, end = task
        ts_cache = {}
        cols = {k: [] for k in ["local_line", "ts", "component", "severity_raw", "thread_id", "body",
                                "template_id", "params", "block_ids"]}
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
                parts = line.split(" ", 5)
                if len(parts) < 6:
                    rejects.append((i, "too_few_fields", line[:500]))
                    continue
                d, t, thr, lvl, comp, content = parts
                key = d + t
                ts = ts_cache.get(key)
                if ts is None:
                    try:
                        ts = calendar.timegm(time.strptime("20" + key, "%Y%m%d%H%M%S"))
                    except ValueError:
                        ts = -1
                    ts_cache[key] = ts
                if ts < 0:
                    rejects.append((i, "bad_timestamp", line[:500]))
                    continue
                if not thr.isdigit():
                    rejects.append((i, "bad_thread_id", line[:500]))
                    continue
                if lvl not in LEVELS:
                    rejects.append((i, "bad_level", line[:500]))
                    continue
                eid, params = _match(content)
                if eid is None:
                    rejects.append((i, "no_template_match", line[:500]))
                    continue
                cols["local_line"].append(i)
                cols["ts"].append(ts)
                cols["component"].append(comp.rstrip(":"))
                cols["severity_raw"].append(lvl)
                cols["thread_id"].append(thr)
                cols["body"].append(content)
                cols["template_id"].append(eid)
                cols["params"].append(params)
                cols["block_ids"].append(list(dict.fromkeys(BLK_RE.findall(content))))
        tbl = pa.table({
            "local_line": pa.array(cols["local_line"], pa.int64()),
            "ts": pa.array(cols["ts"], pa.int64()),
            "component": pa.array(cols["component"], pa.string()),
            "severity_raw": pa.array(cols["severity_raw"], pa.string()),
            "thread_id": pa.array(cols["thread_id"], pa.string()),
            "body": pa.array(cols["body"], pa.string()),
            "template_id": pa.array(cols["template_id"], pa.string()),
            "params": pa.array(cols["params"], pa.list_(pa.string())),
            "block_ids": pa.array(cols["block_ids"], pa.list_(pa.string())),
        })
        return tbl, rejects, n

    def load_labels(self) -> pa.Table:
        lab = pd.read_csv(self.cfg.path("sources", self.name, "label_file"), dtype=str)
        typ = pd.read_csv(self.cfg.path("sources", self.name, "type_file"), usecols=["BlockId", "Type"], dtype=str)
        df = lab.merge(typ, on="BlockId", how="left")
        out = pd.DataFrame({
            "block_id": df["BlockId"].astype(str),
            "label": (df["Label"] == "Anomaly").astype("int8"),
            "type": pd.to_numeric(df["Type"], errors="coerce").astype("Int16"),
        })
        return pa.Table.from_pandas(out, preserve_index=False)
