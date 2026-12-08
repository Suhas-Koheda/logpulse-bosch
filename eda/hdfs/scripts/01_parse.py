"""Parse raw HDFS_v1 HDFS.log into a structured parquet file.

Usage:
    python3 -P scripts/01_parse.py <HDFS.log> <templates.csv> <out.parquet> [<out_block_events.parquet>]

Each raw line looks like:
    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
    date   time   pid level component                   : content (free text)

Output columns (one row per log line):
    line_id, timestamp, pid, level, component, content, block_id (first blk id in line),
    n_blocks (number of blk ids in the line), template_id (E1..E29 per loghub HDFS templates, 'UNK' if none)

Optional 2nd output: one row per (line, block) pair, for lines mentioning several blocks
(e.g. "BLOCK* ask ... to delete blk_a blk_b ..."), so per-block traces are complete.
"""
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BLK_RE = re.compile(r"blk_-?\d+")


def load_templates(path):
    t = pd.read_csv(path)
    pats = []
    for eid, tpl in zip(t.EventId, t.EventTemplate):
        # literal fragments between wildcards, in order; leading/trailing wildcards dropped
        # (a leading '.*?' makes re.search quadratic in line length)
        lits = [p for p in tpl.replace("[*]", "<*>").split("<*>") if p.strip()]
        rx = re.compile(".*?".join(re.escape(p) for p in lits), re.S)
        pats.append((eid, lits[0], rx))
    return pats


TEMPLATES = None


def _init(tpath):
    global TEMPLATES
    TEMPLATES = load_templates(tpath)


def match_template(content):
    for eid, first, rx in TEMPLATES:
        if first in content and rx.search(content):
            return eid
    return "UNK"


def parse_chunk(args):
    path, start, end = args
    dates, times, pids, levels, comps, contents, blk1, nblk, tids, offs = ([] for _ in range(10))
    multi = []  # (local_idx, blk) for lines with >1 block
    with open(path, "rb") as f:
        if start != 0:
            f.seek(start - 1)
            f.readline()  # move to first line starting at >= start; earlier lines belong to previous chunk
        else:
            f.seek(0)
        pos = f.tell()
        i = 0
        while pos <= end:
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            offs.append(pos)
            pos += len(raw)
            parts = line.split(" ", 5)
            if len(parts) < 6:
                parts += [""] * (6 - len(parts))
            d, t, p, lv, comp, content = parts
            dates.append(d)
            times.append(t)
            pids.append(p)
            levels.append(lv)
            comps.append(comp.rstrip(":"))
            contents.append(content)
            bl = BLK_RE.findall(content)
            blk1.append(bl[0] if bl else None)
            nblk.append(len(bl))
            if len(bl) > 1:
                for b in dict.fromkeys(bl):
                    multi.append((i, b))
            tids.append(match_template(content))
            i += 1
    df = pd.DataFrame({
        "offset": np.array(offs, dtype=np.int64),
        "date": dates, "time": times, "pid": pids, "level": levels,
        "component": comps, "content": contents, "block_id": blk1,
        "n_blocks": np.array(nblk, dtype=np.int16), "template_id": tids,
    })
    mdf = pd.DataFrame(multi, columns=["local_idx", "block_id"])
    mdf["offset"] = df["offset"].values[mdf["local_idx"].values] if len(mdf) else np.array([], dtype=np.int64)
    return df, mdf[["offset", "block_id"]]


def main():
    log_path, tpl_path, out_path = sys.argv[1:4]
    out_blk = sys.argv[4] if len(sys.argv) > 4 else None
    size = os.path.getsize(log_path)
    n = 48
    bounds = [size * k // n for k in range(n + 1)]
    # chunk k owns lines whose start offset is in (bounds[k], bounds[k+1]] (first chunk includes 0)
    tasks = [(log_path, bounds[k], bounds[k + 1] - 1 if k < n - 1 else size) for k in range(n)]
    with Pool(12, initializer=_init, initargs=(tpl_path,)) as pool:
        res = pool.map(parse_chunk, tasks)
    df = pd.concat([r[0] for r in res], ignore_index=True)
    mdf = pd.concat([r[1] for r in res], ignore_index=True)
    assert df["offset"].is_monotonic_increasing and df["offset"].is_unique, "chunk overlap/gap"
    df.insert(0, "line_id", np.arange(1, len(df) + 1, dtype=np.int64))
    df["timestamp"] = pd.to_datetime("20" + df["date"] + df["time"], format="%Y%m%d%H%M%S", errors="coerce")
    df["pid"] = pd.to_numeric(df["pid"], errors="coerce").astype("Int32")
    for c in ["level", "component", "template_id"]:
        df[c] = df[c].astype("category")
    bad_ts = df["timestamp"].isna().sum()
    print(f"lines={len(df):,} bad_timestamps={bad_ts} unk_template={(df.template_id == 'UNK').sum():,}")
    print(f"lines without block id={df.block_id.isna().sum():,}; lines with >1 block={(df.n_blocks > 1).sum():,}")
    off2line = pd.Series(df["line_id"].values, index=df["offset"].values)
    out = df[["line_id", "timestamp", "pid", "level", "component", "content", "block_id", "n_blocks", "template_id"]]
    out.to_parquet(out_path, index=False, compression="zstd")
    print("wrote", out_path)
    if out_blk:
        # one row per (line, block): single-block lines + exploded multi-block lines
        single = df.loc[df.n_blocks == 1, ["line_id", "block_id"]]
        mdf["line_id"] = off2line.loc[mdf["offset"].values].values
        be = pd.concat([single, mdf[["line_id", "block_id"]]], ignore_index=True).sort_values("line_id", kind="stable")
        be = be.merge(df[["line_id", "timestamp", "template_id", "level"]], on="line_id", how="left")
        be.to_parquet(out_blk, index=False, compression="zstd")
        print(f"wrote {out_blk}: {len(be):,} (line,block) rows, {be.block_id.nunique():,} blocks")


if __name__ == "__main__":
    main()
