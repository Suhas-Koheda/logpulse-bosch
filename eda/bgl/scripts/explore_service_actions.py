"""Are some alerts caused by planned service actions / environmental monitor events?
Usage: python3 -P scripts/explore_service_actions.py <BGL.parquet> <out_dir>"""
import sys
import numpy as np
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 130)
df = pd.read_parquet(sys.argv[1], columns=["ts_unix", "time", "label", "is_alert", "node", "midplane", "component", "level", "template_id", "content"])
df["label"] = df.label.astype(str); df["template_id"] = df.template_id.astype(str)
inc = pd.read_csv(f"{sys.argv[2]}/incidents_cat30.csv")
svc = df[df.content.str.startswith("PrepareForService", na=False)]
svc_ts = np.sort(svc.ts_unix.to_numpy())
print("PrepareForService lines:", len(svc), "days:", svc.time.dt.date.nunique())
rows = []
for c, g in inc.groupby("category"):
    st = g.start_ts.to_numpy()
    k = np.searchsorted(svc_ts, st)
    prev = np.where(k > 0, st - svc_ts[np.maximum(k - 1, 0)], np.inf)
    rows.append({"category": c, "incidents": len(g), "svc_within_2h_before": np.mean(prev <= 7200)})
r = pd.DataFrame(rows).sort_values("incidents", ascending=False)
print(r[r.svc_within_2h_before > 0].to_string(index=False, float_format=lambda v: f"{v:.0%}"))
# random-time reference
rng = np.random.default_rng(0)
t = rng.integers(df.ts_unix.min() + 7200, df.ts_unix.max(), 5000)
k = np.searchsorted(svc_ts, t)
print("reference: random times with PrepareForService in prior 2h:", f"{np.mean((t - svc_ts[np.maximum(k-1,0)]) <= 7200):.1%}")
# example: a KERNPOW/KERNSERV incident with service action before
for cat in ["KERNPOW", "KERNSERV", "LINKIAP"]:
    g = inc[inc.category == cat]
    for row in g.itertuples():
        k = np.searchsorted(svc_ts, row.start_ts)
        if k > 0 and row.start_ts - svc_ts[k - 1] <= 7200:
            h = df[(df.ts_unix >= svc_ts[k - 1] - 1) & (df.ts_unix <= row.start_ts + 1) & (df.component.isin(["HARDWARE", "MONITOR", "DISCOVERY", "MMCS", "LINKCARD"]) | df.is_alert)]
            print(f"\n--- {cat} at {row.start}")
            for z in pd.concat([h.head(3), h[h.is_alert].head(2)]).drop_duplicates().itertuples():
                print(f"   {z.time} {z.label:8s} {z.component:9s} {z.level:8s} {z.node:22s} {z.content[:100]}")
            break
# temperature over limit
tl = df[df.content.str.contains("Temperature Over Limit", na=False)]
print("\nTemperature Over Limit lines:", len(tl), "nodes:", tl.node.nunique(), "days:", sorted(tl.time.dt.date.unique().astype(str)))
for d0 in tl.time.dt.floor("D").unique():
    tt = tl[tl.time.dt.floor("D") == d0].ts_unix
    a = df[df.is_alert & (df.ts_unix >= tt.min() - 3600) & (df.ts_unix <= tt.max() + 6 * 3600)]
    print(f"  {pd.Timestamp(d0).date()}: {len(tt)} lines {tl[tl.ts_unix.isin(tt)].time.min()}..{tl[tl.ts_unix.isin(tt)].time.max()}; alerts in [-1h,+6h]: {a.label.value_counts().head(4).to_dict()}")
