"""Print complete example traces (all lines of one block) for a normal block and several anomaly types.

Usage: python3 -P scripts/06_examples.py <HDFS_v1.parquet> <block_table.parquet>
"""
import sys

import pandas as pd

pq_path, bt_path = sys.argv[1:3]
bt = pd.read_parquet(bt_path).set_index("block_id")
EIDS = [f"E{i}" for i in range(1, 30)]
canon = (bt.E5 == 3) & (bt.E22 == 1) & (bt.E11 == 3) & (bt.E9 == 3) & (bt.E26 == 3) & (bt.E21 == 3) & (bt.E23 == 3) & (bt.n_lines == 19)
pick = {"normal (canonical 19-line trace)": bt[canon & (bt.y == 0)].sort_values("t_start").index[1000]}
for t in [31, 3, 5, 4, 0]:
    cand = bt[(bt.y == 1) & (bt.Type == t)].sort_values("t_start")
    pick[f"anomaly type {t}"] = cand.index[len(cand) // 2]
df = pd.read_parquet(pq_path, columns=["line_id", "timestamp", "pid", "level", "component", "content", "block_id", "template_id"],
                     filters=[("block_id", "in", list(pick.values()))])
for name, b in pick.items():
    r = bt.loc[b]
    print(f"\n### {name}: {b}  label={r.Label} type={r.Type} lines={r.n_lines} warn={r.n_warn}")
    for _, l in df[df.block_id == b].sort_values("line_id").iterrows():
        print(f"{l.timestamp:%y%m%d %H%M%S} {l.pid} {l.level} {l.component}: {l.content}   [{l.template_id}]")
