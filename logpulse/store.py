"""Read access to the contract tables (never to labels; see logpulse.evaluation.labels)."""
from __future__ import annotations

import json

import duckdb
import pandas as pd

from . import config as cfgmod

TIDS = [f"E{i}" for i in range(1, 30)]


class Store:
    def __init__(self, source: str = "hdfs_v1", cfg=None):
        self.cfg = cfg or cfgmod.load()
        self.source = source
        self.dir = self.cfg.contract_dir(source)
        self.con = duckdb.connect()
        for t in ["events", "block_sessions", "node_windows", "cluster_windows"]:
            self.con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{self.dir / (t + '.parquet')}')")

    def path(self, table: str):
        return self.dir / f"{table}.parquet"

    def df(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def catalog(self) -> pd.DataFrame:
        return pd.DataFrame(json.loads((self.dir / "template_catalog.json").read_text())).set_index("template_id")

    def sessions(self, columns: str = "*") -> pd.DataFrame:
        return self.df(f"SELECT {columns} FROM block_sessions ORDER BY block_id")

    def count_matrix(self) -> pd.DataFrame:
        """block_id-indexed frame with E1..E29 count columns plus alloc_ts, last_ts and split."""
        s = self.sessions("block_id, alloc_ts, first_ts, last_ts, split, count_vector")
        m = pd.DataFrame(s["count_vector"].tolist(), columns=TIDS, index=s["block_id"]).astype("int32")
        for c in ["alloc_ts", "first_ts", "last_ts", "split"]:
            m[c] = s[c].values
        return m

    def block_lines(self, block_ids, limit_per_block: int = 200) -> pd.DataFrame:
        """Raw log lines (event_id, ts, template_id, severity_raw, body) for the given blocks, in log order."""
        ids = list(block_ids)
        if not ids:
            return pd.DataFrame(columns=["block_id", "event_id", "line_no", "ts", "template_id", "severity_raw", "body"])
        self.con.register("_ids", pd.DataFrame({"block_id": ids}))
        out = self.df(f"""
            SELECT * FROM (
              SELECT b.block_id, e.event_id, e.line_no, e.ts, e.template_id, e.severity_raw, e.thread_id, e.body,
                     row_number() OVER (PARTITION BY b.block_id ORDER BY e.line_no) AS rn
              FROM (SELECT *, unnest(block_ids) AS block_id FROM events) e JOIN _ids b USING (block_id))
            WHERE rn <= {int(limit_per_block)} ORDER BY block_id, line_no""")
        self.con.unregister("_ids")
        return out.drop(columns=["rn"])
