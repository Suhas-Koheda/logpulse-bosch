"""Temporal + spatial structure of alerts: group alert lines into incidents.

Usage: python3 -P scripts/03_incidents.py <BGL.parquet> <out_dir>

Incident definitions used:
  * per-category incident: consecutive alert lines of the SAME category whose gap is <= G
    minutes (G in 1, 5, 30, 60, 360).
  * global "episode": alert lines of ANY category merged with gap <= 30 min.
Outputs: <out_dir>/03_incidents.txt, incidents_cat30.csv, episodes30.csv
"""
import sys

import numpy as np
import pandas as pd

pq, out = sys.argv[1:3]
cols = ["ts_unix", "time", "label", "is_alert", "node", "rack", "midplane", "nodecard",
        "node_kind", "component", "level", "template_id", "content"]
df = pd.read_parquet(pq, columns=cols)
al = df[df.is_alert].copy()
al["label"] = al["label"].astype(str)
al = al.sort_values(["ts_unix", "time"]).reset_index(drop=True)
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.max_rows", 200)


def group_ids(ts, gap_s):
    """ts sorted; new group when gap > gap_s."""
    new = np.r_[True, np.diff(ts) > gap_s]
    return np.cumsum(new) - 1


p("=== ALERTS PER CATEGORY: lines vs incidents ===")
rows = []
for cat, g in al.groupby("label"):
    ts = g["ts_unix"].to_numpy()
    r = {"category": cat, "lines": len(g), "nodes": g["node"].nunique(),
         "midplanes": g["midplane"].nunique(), "days": g["time"].dt.date.nunique()}
    for G in [1, 5, 30, 60, 360]:
        r[f"inc_{G}m"] = int(group_ids(ts, G * 60).max() + 1)
    rows.append(r)
cat = pd.DataFrame(rows).sort_values("lines", ascending=False).set_index("category")
tot = cat.sum(numeric_only=True)
p(cat.to_string())
p("TOTAL", tot.to_dict())
p(f"\nlines per incident (30-min, per category): {tot['lines']/tot['inc_30m']:.0f}")
cat.to_csv(f"{out}/alert_categories.csv")

# per-category incidents with G=30 min -> table with details
inc_rows = []
for c, g in al.groupby("label"):
    gid = group_ids(g["ts_unix"].to_numpy(), 30 * 60)
    g = g.assign(gid=gid)
    for k, h in g.groupby("gid"):
        inc_rows.append({
            "category": c, "start": h["time"].iloc[0], "end": h["time"].iloc[-1],
            "start_ts": int(h["ts_unix"].iloc[0]), "end_ts": int(h["ts_unix"].iloc[-1]),
            "lines": len(h), "nodes": h["node"].nunique(), "midplanes": h["midplane"].nunique(),
            "racks": h["rack"].nunique(), "top_node": h["node"].value_counts().index[0],
            "top_node_share": h["node"].value_counts(normalize=True).iloc[0],
            "first_node": h["node"].iloc[0], "first_midplane": h["midplane"].iloc[0],
            "template": h["template_id"].value_counts().index[0]})
inc = pd.DataFrame(inc_rows).sort_values("start_ts").reset_index(drop=True)
inc["duration_min"] = (inc["end_ts"] - inc["start_ts"]) / 60
inc.to_csv(f"{out}/incidents_cat30.csv", index=False)
p(f"\nper-category 30-min incidents: {len(inc)}")
p("lines per incident describe:\n" + inc["lines"].describe(percentiles=[.5, .9, .99]).to_string())
p("duration (min) describe:\n" + inc["duration_min"].describe(percentiles=[.5, .9, .99]).to_string())
p("nodes per incident describe:\n" + inc["nodes"].describe(percentiles=[.5, .9, .99]).to_string())
p(f"incidents with 1 line: {(inc.lines==1).sum()}  with >=1000 lines: {(inc.lines>=1000).sum()} "
  f"(these hold {inc.loc[inc.lines>=1000,'lines'].sum()/inc.lines.sum():.1%} of alert lines)")
p(f"incidents on a single node: {(inc.nodes==1).sum()} ; spanning >=2 midplanes: {(inc.midplanes>=2).sum()} ;"
  f" >=10 midplanes: {(inc.midplanes>=10).sum()} ; >=2 racks: {(inc.racks>=2).sum()}")
p("\n20 largest incidents (by lines):")
p(inc.sort_values("lines", ascending=False).head(20)[
    ["category", "start", "duration_min", "lines", "nodes", "midplanes", "racks", "top_node", "top_node_share"]].to_string())

# alert-line concentration by node
an = al["node"].value_counts()
an = an[an > 0]
p(f"\nnodes with >=1 alert: {len(an)} ; top node {an.index[0]} has {an.iloc[0]} alert lines ({an.iloc[0]/len(al):.1%})")
p("top 10 alert nodes:\n" + an.head(10).to_string())
for nd in an.index[:3]:
    h = al[al.node == nd]
    p(f"  {nd}: categories {h['label'].value_counts().head(3).to_dict()} from {h['time'].min()} to {h['time'].max()}")

# global episodes (any category, gap 30 min)
gid = group_ids(al["ts_unix"].to_numpy(), 30 * 60)
al["ep"] = gid
ep = al.groupby("ep").agg(start=("time", "first"), end=("time", "last"), start_ts=("ts_unix", "first"),
                          end_ts=("ts_unix", "last"), lines=("label", "size"),
                          categories=("label", lambda s: ",".join(s.value_counts().index[:4])),
                          ncat=("label", "nunique"), nodes=("node", "nunique"),
                          midplanes=("midplane", "nunique"), racks=("rack", "nunique"))
ep["duration_min"] = (ep["end_ts"] - ep["start_ts"]) / 60
ep.to_csv(f"{out}/episodes30.csv")
p(f"\nGLOBAL EPISODES (any category, 30-min gap): {len(ep)}")
p("lines describe:\n" + ep["lines"].describe(percentiles=[.5, .9, .99]).to_string())
p(f"episodes with >1 category: {(ep.ncat>1).sum()}")
p("most common category mixes in multi-category episodes:\n" +
  ep.loc[ep.ncat > 1, "categories"].value_counts().head(15).to_string())

# time between incidents (per category) and alert-free stretches
gaps = np.diff(np.sort(ep["start_ts"].to_numpy())) / 3600
p("\nhours between consecutive episodes describe:\n" + pd.Series(gaps).describe(percentiles=[.1, .5, .9]).to_string())
days = pd.Series(1, index=al["time"].dt.floor("D")).groupby(level=0).size()
alld = pd.date_range(df["time"].min().floor("D"), df["time"].max().floor("D"), freq="D")
p(f"days with >=1 alert line: {len(days)} of {len(alld)}")

# 5-minute window view (used in evaluation)
w = (df["ts_unix"] // 300)
win = pd.DataFrame({"w": w, "a": df["is_alert"]}).groupby("w")["a"].agg(["size", "sum"])
p(f"\nnon-empty 5-min windows: {len(win)} ; windows containing >=1 alert: {(win['sum']>0).sum()} "
  f"({(win['sum']>0).mean():.1%})")
allw = (df["ts_unix"].max() // 300) - (df["ts_unix"].min() // 300) + 1
p(f"all 5-min windows in span: {allw} ; alert windows as share of span: {(win['sum']>0).sum()/allw:.1%}")

open(f"{out}/03_incidents.txt", "w").write("\n".join(lines))
