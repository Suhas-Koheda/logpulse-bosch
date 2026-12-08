"""Spatial spread, recurrence, root-cause ordering, normal spikes, numeric signals.

Usage: python3 -P scripts/05_spatial_spikes_numeric.py <BGL.parquet> <out_dir>
Needs out_dir/incidents_cat30.csv (03_incidents.py).
"""
import re
import sys

import numpy as np
import pandas as pd

pq, out = sys.argv[1:3]
cols = ["ts_unix", "time", "label", "is_alert", "node", "rack", "midplane", "nodecard",
        "node_kind", "component", "level", "template_id", "content"]
df = pd.read_parquet(pq, columns=cols)
df["template_id"] = df["template_id"].astype(str)
df["label"] = df["label"].astype(str)
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_rows", 200)

# ---------------- 1. spatial footprint of incidents --------------------------------------
inc = pd.read_csv(f"{out}/incidents_cat30.csv")


def footprint(r):
    if r.nodes == 1:
        return "1 single node"
    if r.midplanes <= 1:
        return "2 within one midplane"
    if r.midplanes < 32:
        return "3 2-31 midplanes"
    return "4 >=32 midplanes (system-wide)"


inc["footprint"] = inc.apply(footprint, axis=1)
p("=== 1. SPATIAL FOOTPRINT of per-category incidents (30-min grouping) ===")
ft = inc.groupby("footprint").agg(incidents=("lines", "size"), alert_lines=("lines", "sum"))
ft["share_lines"] = (ft.alert_lines / ft.alert_lines.sum()).map("{:.1%}".format)
p(ft.to_string())
ct = pd.crosstab(inc["category"], inc["footprint"])
ct = ct.loc[inc["category"].value_counts().index]
p("\nfootprint by category (number of incidents):\n" + ct.head(20).to_string())

# how fast do system-wide incidents spread?
sw = inc[inc.midplanes >= 32].copy()
p(f"\nsystem-wide incidents: {len(sw)} ; median duration {sw.duration_min.median():.1f} min ; "
  f"median nodes {sw.nodes.median():.0f}")
al = df[df.is_alert].sort_values("ts_unix")
for _, r in sw.sort_values("lines", ascending=False).head(3).iterrows():
    h = al[(al.label == r.category) & (al.ts_unix >= r.start_ts) & (al.ts_unix <= r.end_ts)]
    first_mp = h.groupby("midplane", observed=True)["ts_unix"].min().sort_values()
    t50 = (first_mp.iloc[len(first_mp) // 2] - r.start_ts)
    t100 = (first_mp.iloc[-1] - r.start_ts)
    p(f"  {r.category} {r.start}: {r.lines} lines, {r.nodes} nodes, {r.midplanes} midplanes; "
      f"half of midplanes hit after {t50}s, all after {t100}s; node kinds {h.node_kind.value_counts().head(2).to_dict()}")
    p(f"     first line: {h.iloc[0].node} {h.iloc[0].content[:100]}")

# ---------------- 2. root-cause ordering: which category precedes which (same node / midplane) ---
p("\n=== 2. ORDERING: category A on the SAME node within 10 min BEFORE a category-B incident ===")
alc = al[["ts_unix", "node", "midplane", "label"]].copy()
by_node = {k: (g["ts_unix"].to_numpy(), g["label"].to_numpy()) for k, g in alc.groupby("node", observed=True)}
pairs = {}
for r in inc.itertuples():
    if r.nodes > 4:  # focus on local incidents
        continue
    ts, lb = by_node.get(r.first_node, (np.array([]), np.array([])))
    lo, hi = np.searchsorted(ts, r.start_ts - 600), np.searchsorted(ts, r.start_ts)
    for a in set(lb[lo:hi]) - {r.category}:
        pairs[(a, r.category)] = pairs.get((a, r.category), 0) + 1
loc_counts = inc[inc.nodes <= 4]["category"].value_counts()
pr = pd.DataFrame([{"A(before)": a, "B(incident)": b, "count": c,
                    "share_of_B_incidents": c / loc_counts[b]} for (a, b), c in pairs.items()])
if len(pr):
    pr = pr.sort_values("count", ascending=False)
    pr["share_of_B_incidents"] = pr["share_of_B_incidents"].map("{:.0%}".format)
    p(pr.head(15).to_string(index=False))
# same-second co-occurrence KERNMC -> KERNRTSP
mc = inc[inc.category == "KERNMC"]
rt = inc[inc.category == "KERNRTSP"]
p(f"KERNMC incidents {len(mc)}, KERNRTSP incidents {len(rt)}")

# ---------------- 3. recurrence: does a node that failed fail again? --------------------------
p("\n=== 3. RECURRENCE of single-node incidents on the same node ===")
loc = inc[(inc.nodes == 1) & inc.first_node.str.contains(":J", na=False)].sort_values("start_ts")
nxt = []
for nd, g in loc.groupby("first_node"):
    t = g.start_ts.to_numpy()
    for i in range(len(t)):
        later = t[(t > t[i])]
        nxt.append((later.min() - t[i]) / 3600 if len(later) else np.inf)
nxt = np.array(nxt)
span_h = (df.ts_unix.max() - df.ts_unix.min()) / 3600
n_nodes_ever = loc.first_node.nunique()
p(f"single-node incidents {len(loc)} on {n_nodes_ever} distinct nodes")
for H in [1, 6, 24, 168]:
    p(f"  P(same node has another single-node incident within {H:>3}h) = {np.mean(nxt <= H):.1%}")
# baseline: probability a random node among the 65,536+1024 gets a single-node incident in a random H-hour window
tot_nodes = df.loc[df.node_kind.isin(["compute_node", "io_node"]), "node"].nunique()
for H in [24, 168]:
    p(f"  baseline: P(random node gets one within {H}h) ~= {len(loc) * H / span_h / tot_nodes:.4%}")
rep = loc.first_node.value_counts()
p("nodes with most single-node incidents:\n" + rep.head(8).to_string())

# ---------------- 4. normal spikes vs anomalies ----------------------------------------------
p("\n=== 4. NORMAL SPIKES vs ANOMALIES (hourly) ===")
hr = df["time"].dt.floor("h")
H = df.groupby(hr).agg(lines=("is_alert", "size"), alerts=("is_alert", "sum"))
top_t = df.groupby([hr, "template_id"]).size().rename("n").reset_index().sort_values("n", ascending=False)
top_t = top_t.drop_duplicates("time").set_index("time")
H["top_template"] = top_t["template_id"]
H["top_share"] = (top_t["n"] / H["lines"]).round(2)
H["alert_share"] = (H.alerts / H.lines).round(3)
p("20 busiest hours:\n" + H.sort_values("lines", ascending=False).head(20).to_string())
q99 = H.lines.quantile(0.99)
big = H[H.lines >= q99]
p(f"\nhours >= p99 volume ({q99:.0f} lines/h): {len(big)} ; of these with ANY alert: {(big.alerts > 0).mean():.0%} ;"
  f" with alert share >= 10%: {(big.alert_share >= .1).mean():.0%}")
p(f"all non-empty hours: {len(H)} ; with any alert: {(H.alerts > 0).mean():.0%}")
# volume-only detector: flag hour if lines > threshold; evaluate vs 'hour has alert'
for q in [0.5, 0.9, 0.99]:
    th = H.lines.quantile(q)
    f = H.lines > th
    y = H.alerts > 0
    p(f"  'volume > p{int(q*100)} ({th:.0f}/h)' as alert detector: precision {y[f].mean():.0%} recall {f[y].mean():.0%}")
# what dominates the biggest non-alert bursts
na = df[~df.is_alert]
burst_hours = H.sort_values("lines", ascending=False).head(50).index
bt = na[hr[~df.is_alert].isin(burst_hours)]["template_id"].value_counts().head(8)
p("templates making up the 50 busiest hours (non-alert lines):\n" + bt.to_string())

# ---------------- 5. numeric signals embedded in messages ------------------------------------
p("\n=== 5. NUMERIC SIGNALS in message text ===")
SPECS = [
    ("E38", r"CE sym (\d+), at (0x[0-9a-f]+), mask (0x[0-9a-f]+)", ["symbol", "address", "mask"]),
    ("E354", r"total of (\d+) ddr error", ["ddr_errors"]),
    ("E355", r"total of (\d+) ddr error\(s\) detected and corrected over (\d+) seconds", ["ddr_errors", "seconds"]),
    ("E11", r"(\d+) L3 EDRAM error", ["l3_errors"]),
    ("E22", r"(\d+) total interrupts\. (\d+) critical input interrupts\. (\d+) microseconds total spent on critical input interrupts, (\d+) microseconds max",
     ["interrupts", "crit_interrupts", "crit_us_total", "crit_us_max"]),
    ("E12", r"(\d+) microseconds spent in the rbs signal handler during (\d+) calls\. (\d+) microseconds", ["rbs_us", "rbs_calls", "rbs_us_max"]),
    ("E6", r"(\d+) double-hummer alignment exceptions", ["dh_align_exc"]),
    ("E9", r"(\d+) floating point alignment exceptions", ["fp_align_exc"]),
    ("E69", r"ciod: generated (\d+) core files", ["core_files"]),
    ("E197", r"#ofDirtyLines: (\d+) out of 1024 #ofDirtyDblWord: (\d+) out of 4096", ["dirty_lines", "dirty_dblword"]),
    ("E259", r"slept (\d+) seconds, retrying \((\d+)\)", ["slept_s", "retry"]),
    ("E59", r"program image too big, (\d+) > (\d+)", ["image_bytes", "limit_bytes"]),
    ("E18", r"(\d+) torus receiver", ["torus_rx_errors"]),
    ("E21", r"(\d+) torus (?:sender|receiver)", ["torus_errors"]),
]
rows = []
for tid, rx, names in SPECS:
    sub = df[df.template_id == tid]
    ex = sub["content"].str.extract(rx)
    ex.columns = names
    num = ex[names[0]]
    if names[0] in ("address",):
        continue
    v = pd.to_numeric(num, errors="coerce").dropna()
    if not len(v):
        continue
    rows.append({"template": tid, "field": names[0], "lines": len(sub), "nodes": sub.node.nunique(),
                 "days": sub.time.dt.date.nunique(), "min": v.min(), "median": v.median(),
                 "p99": v.quantile(.99), "max": v.max(), "example": sub["content"].iloc[0][:80]})
    for extra in names[1:]:
        if extra in ("address", "mask"):
            continue
        v2 = pd.to_numeric(ex[extra], errors="coerce").dropna()
        rows.append({"template": tid, "field": extra, "lines": len(sub), "nodes": sub.node.nunique(),
                     "days": sub.time.dt.date.nunique(), "min": v2.min(), "median": v2.median(),
                     "p99": v2.quantile(.99), "max": v2.max(), "example": ""})
NS = pd.DataFrame(rows)
p(NS.to_string(index=False))
NS.to_csv(f"{out}/numeric_signals.csv", index=False)

# ddr correctable errors per node: do the heavy-CE nodes later fail?
ce = df[df.template_id.isin(["E38", "E4", "E5", "E354", "E355"])]
cen = ce.groupby("node", observed=True).agg(ce_lines=("ts_unix", "size"), first=("ts_unix", "min"))
cen = cen[cen.ce_lines > 0]
loc_nodes = loc.groupby("first_node").start_ts.min()
alert_nodes_any = al.groupby("node", observed=True).ts_unix.min()
cen["later_local_incident"] = [(n in loc_nodes.index) and (loc_nodes[n] > f) for n, f in zip(cen.index, cen["first"])]
p(f"\nnodes with ANY DDR correctable-error lines: {len(cen)} ; of these with a later single-node incident: "
  f"{cen.later_local_incident.mean():.1%} ; for top-100 CE nodes: {cen.sort_values('ce_lines', ascending=False).head(100).later_local_incident.mean():.1%}")
all_local_rate = loc.first_node.nunique() / tot_nodes
p(f"baseline: share of all compute/io nodes with any single-node incident: {all_local_rate:.1%}")
st = df[df.template_id.isin(["E106", "E113", "E114", "E115", "E112", "E143"])]
stn = st.node.unique()
p(f"nodes that logged 'ddr: Suppressing further CE' / 'Unable to steer ... consider replacing the card': {len(stn)} ; "
  f"of these with ANY later alert on same node: {np.mean([(n in alert_nodes_any.index) and alert_nodes_any[n] > st[st.node == n].ts_unix.min() for n in stn]):.1%}")

# daily CE trend vs daily alert incidents (system level)
day = df.time.dt.floor("D")
d = pd.DataFrame({"ce": df.template_id.isin(["E38", "E4", "E5", "E354", "E355"]).groupby(day).sum()})
inc["day"] = pd.to_datetime(inc.start).dt.floor("D")
d["incidents"] = inc.groupby("day").size().reindex(d.index, fill_value=0)
d["inc_next_day"] = d["incidents"].shift(-1)
p(f"\nSpearman corr (daily CE lines, incidents same day): {d[['ce','incidents']].corr('spearman').iloc[0,1]:.2f} ; "
  f"(daily CE, incidents next day): {d[['ce','inc_next_day']].dropna().corr('spearman').iloc[0,1]:.2f}")
d.to_csv(f"{out}/daily_ce_vs_incidents.csv")

open(f"{out}/05_spatial_spikes_numeric.txt", "w").write("\n".join(lines))
