"""Basic overview: time span, volume, fields, nodes, templates, labels.

Usage: python3 -P scripts/02_overview.py <BGL.parquet> <out_dir>
Writes text tables to <out_dir>/02_overview.txt and a few CSVs.
"""
import sys

import numpy as np
import pandas as pd

pq, out = sys.argv[1:3]
df = pd.read_parquet(pq)
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_rows", 200)

N = len(df)
p("=== SIZE / TIME ===")
p("rows", N)
p("time range (local, from full timestamp):", df["time"].min(), "->", df["time"].max())
utc = pd.to_datetime(df["ts_unix"], unit="s")
p("time range (UTC, from unix ts):", utc.min(), "->", utc.max())
span_days = (df["ts_unix"].max() - df["ts_unix"].min()) / 86400
p(f"span days: {span_days:.1f}")
off = ((df["time"].dt.floor("s") - utc).dt.total_seconds() / 3600).round(2)
p("local - UTC offset (hours) counts:\n" + off.value_counts().to_string())
p("unix ts non-decreasing in file order:", bool((np.diff(df["ts_unix"].to_numpy()) >= 0).all()),
  " #decreases:", int((np.diff(df["ts_unix"].to_numpy()) < 0).sum()))

# use UTC-based time for gaps (immune to DST jump)
ts = np.sort(df["ts_unix"].to_numpy())
gaps = np.diff(ts)
order = np.argsort(gaps)[::-1][:15]
p("\nlargest gaps between consecutive lines (hours, start UTC-7 local approx):")
for k in order:
    p(f"  {gaps[k]/3600:7.1f} h  from {pd.to_datetime(ts[k], unit='s') - pd.Timedelta(hours=7)}")
p("gaps > 1h:", int((gaps > 3600).sum()), " > 6h:", int((gaps > 6 * 3600).sum()),
  " > 24h:", int((gaps > 86400).sum()))

day = df["time"].dt.floor("D")
perday = day.value_counts().sort_index()
alld = pd.date_range(perday.index.min(), perday.index.max(), freq="D")
perday = perday.reindex(alld, fill_value=0)
p("\nlines/day: days in span", len(perday), "days with 0 lines", int((perday == 0).sum()))
p(perday.describe().to_string())
p("top 10 busiest days:\n" + perday.sort_values(ascending=False).head(10).to_string())
perday.to_csv(f"{out}/lines_per_day.csv", header=["lines"])
month = df["time"].dt.to_period("M")
p("\nlines per month:\n" + month.value_counts().sort_index().to_string())
hr = df["time"].dt.floor("h").value_counts()
allh = pd.date_range(hr.index.min(), hr.index.max(), freq="h")
hr = hr.reindex(allh, fill_value=0)
p("\nlines/hour describe:\n" + hr.describe().to_string())
p("hours with 0 lines:", int((hr == 0).sum()), "of", len(hr))
p("share of all lines in top 1% of hours:", f"{hr.sort_values(ascending=False).head(len(hr)//100).sum()/N:.1%}")
p("share of all lines in top 10 hours:", f"{hr.sort_values(ascending=False).head(10).sum()/N:.1%}")
p("hour-of-day profile (avg lines):\n" + df["time"].dt.hour.value_counts().sort_index().to_string())
p("day-of-week profile:\n" + df["time"].dt.day_name().value_counts().to_string())

p("\n=== FIELDS ===")
p("type:\n" + df["type"].value_counts().to_string())
p("component:\n" + df["component"].value_counts().to_string())
p("level:\n" + df["level"].value_counts().to_string())
p("component x level:\n" + pd.crosstab(df["component"], df["level"]).to_string())
p("node_repeat equals node:", df["node_repeat_ok"].mean())

p("\n=== NODES ===")
p("unique node strings:", df["node"].nunique())
p("node kinds (lines):\n" + df["node_kind"].value_counts().to_string())
p("unique per kind:\n" + df.groupby("node_kind", observed=True)["node"].nunique().to_string())
p("racks", df["rack"].nunique(), "midplanes", df["midplane"].nunique(), "nodecards", df["nodecard"].nunique())
vc = df["node"].value_counts()
p("top 15 nodes by lines:\n" + vc.head(15).to_string())
p(f"top 10 nodes share: {vc.head(10).sum()/N:.1%}; top 100: {vc.head(100).sum()/N:.1%}; top 1%({len(vc)//100}): {vc.head(len(vc)//100).sum()/N:.1%}")
p("lines per node describe:\n" + vc.describe().to_string())
cn = df[df.node_kind == "compute_node"]["node"].value_counts()
cn = cn[cn > 0]
p("compute nodes that ever logged:", len(cn), "(BG/L has 65,536 compute nodes)")
io = df[df.node_kind == "io_node"]["node"].value_counts()
io = io[io > 0]
p("io nodes that ever logged:", len(io), "(LLNL BG/L: 1,024 I/O nodes)")

p("\n=== TEMPLATES ===")
tv = df["template_id"].value_counts()
tv = tv[tv > 0]
p("distinct templates used:", len(tv), "(of", df["template_id"].cat.categories.size, "defined incl. X*/unmatched)")
p("distinct masked keys (own masking):", df["mask_key"].nunique())
cum = tv.cumsum() / N
for k in [1, 3, 5, 10, 20, 50]:
    p(f"  top {k:3d} templates cover {cum.iloc[k-1]:.1%} of lines")
p("templates with <10 lines:", int((tv < 10).sum()), " <100:", int((tv < 100).sum()),
  " single-line:", int((tv == 1).sum()))
tm = pd.read_csv(f"{out}/templates_used.csv").set_index("EventId")["EventTemplate"]
top = tv.head(25).to_frame("lines")
top["share"] = (top["lines"] / N).map("{:.2%}".format)
top["alert_share"] = df.groupby("template_id", observed=True)["is_alert"].mean().reindex(top.index).map("{:.1%}".format)
top["template"] = tm.reindex(top.index).str.slice(0, 90)
p("top 25 templates:\n" + top.to_string())

p("\n=== LABELS ===")
p(f"alert lines: {df.is_alert.sum():,} ({df.is_alert.mean():.2%})")
lab = df.loc[df.is_alert, "label"].value_counts()
lab = lab[lab > 0]
p("alert categories:", len(lab))
p((lab.to_frame("lines").assign(share=lambda d: (d.lines / d.lines.sum()).map("{:.1%}".format))).to_string())
p("level x alert:\n" + pd.crosstab(df["level"], df["is_alert"], margins=True).to_string())
p("component x alert:\n" + pd.crosstab(df["component"], df["is_alert"], margins=True).to_string())
fatal = df["level"].isin(["FATAL", "FAILURE"])
tp = (fatal & df.is_alert).sum(); fp = (fatal & ~df.is_alert).sum(); fn = (~fatal & df.is_alert).sum()
p(f"rule 'level in FATAL/FAILURE => alert': precision {tp/(tp+fp):.3f} recall {tp/(tp+fn):.3f}")
sev = df["level"].isin(["FATAL", "FAILURE", "SEVERE", "ERROR"])
tp = (sev & df.is_alert).sum(); fp = (sev & ~df.is_alert).sum(); fn = (~sev & df.is_alert).sum()
p(f"rule 'level in FATAL/FAILURE/SEVERE/ERROR => alert': precision {tp/(tp+fp):.3f} recall {tp/(tp+fn):.3f}")
p("label x level (alert categories):\n" + pd.crosstab(df.loc[df.is_alert, "label"].astype(str), df.loc[df.is_alert, "level"].astype(str)).to_string())

# how much is the label determined by template?
g = df.groupby("template_id", observed=True)["is_alert"].agg(["mean", "size"])
pure = g[(g["mean"] == 0) | (g["mean"] == 1)]
mixed = g[(g["mean"] > 0) & (g["mean"] < 1)]
p(f"\ntemplates purely non-alert: {(g['mean']==0).sum()}, purely alert: {(g['mean']==1).sum()}, mixed: {len(mixed)}")
p(f"lines in mixed templates: {mixed['size'].sum():,} ({mixed['size'].sum()/N:.2%})")
# majority-vote-by-template classifier accuracy (upper bound for 'label = f(template)')
maj = df.groupby("template_id", observed=True)["is_alert"].transform("mean") >= 0.5
tp = (maj & df.is_alert).sum(); fp = (maj & ~df.is_alert).sum(); fn = (~maj & df.is_alert).sum()
p(f"'label = majority label of its template' -> precision {tp/(tp+fp):.4f} recall {tp/(tp+fn):.4f} F1 {2*tp/(2*tp+fp+fn):.4f}")
# same with template + component + level
key = df["template_id"].astype(str) + "|" + df["component"].astype(str) + "|" + df["level"].astype(str)
maj2 = df.groupby(key)["is_alert"].transform("mean") >= 0.5
tp = (maj2 & df.is_alert).sum(); fp = (maj2 & ~df.is_alert).sum(); fn = (~maj2 & df.is_alert).sum()
p(f"'label = majority of (template,component,level)' -> precision {tp/(tp+fp):.4f} recall {tp/(tp+fn):.4f} F1 {2*tp/(2*tp+fp+fn):.4f}")
mx = mixed.sort_values("size", ascending=False).head(15).copy()
mx["template"] = tm.reindex(mx.index).str.slice(0, 80)
p("biggest mixed templates (alert share = mean):\n" + mx.to_string())
# for mixed templates, how do alert/non-alert lines differ? show level/component split
for t in mx.index[:6]:
    sub = df[df.template_id == t]
    p(f"\n  template {t}: alert by level/component")
    p(pd.crosstab([sub["component"].astype(str), sub["level"].astype(str)], sub["label"].astype(str)).to_string())

# category -> templates
p("\nalert category -> top templates:")
for c in lab.index:
    sub = df[df.label == c]["template_id"].value_counts()
    sub = sub[sub > 0].head(3)
    p(f"  {c:9s} " + "; ".join(f"{t}({n}) {tm.get(t, '')[:60]}" for t, n in sub.items()))

# FATAL non-alerts: what are they?
fna = df[fatal & ~df.is_alert]["template_id"].value_counts()
fna = fna[fna > 0].head(12).to_frame("lines")
fna["template"] = tm.reindex(fna.index).str.slice(0, 90)
p("\nFATAL/FAILURE but NOT alert - top templates:\n" + fna.to_string())
ina = df[(df.level == "INFO") & df.is_alert]["template_id"].value_counts()
ina = ina[ina > 0].head(12).to_frame("lines")
ina["template"] = tm.reindex(ina.index).str.slice(0, 90)
p("\nINFO but alert - top templates:\n" + ina.to_string())

open(f"{out}/02_overview.txt", "w").write("\n".join(lines))
