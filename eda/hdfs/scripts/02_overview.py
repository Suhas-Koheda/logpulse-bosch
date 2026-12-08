"""Line-level overview of HDFS_v1: scale, time, volume, components, levels, templates, identifiers.

Usage: python3 -P scripts/02_overview.py <HDFS_v1.parquet> <templates.csv> <figdir> <outdir>
Writes small CSV summaries into <outdir> and figures into <figdir>.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pq_path, tpl_path, figdir, outdir = sys.argv[1:5]
os.makedirs(figdir, exist_ok=True)
os.makedirs(outdir, exist_ok=True)

df = pd.read_parquet(pq_path)
tpl = pd.read_csv(tpl_path).set_index("EventId")["EventTemplate"]
N = len(df)
print(f"== lines: {N:,}")
print("columns:", list(df.columns))

# ---------- time ----------
ts = df["timestamp"]
print(f"time span: {ts.min()} -> {ts.max()}  ({(ts.max() - ts.min()).total_seconds() / 3600:.2f} h)")
print("timestamps monotonic (file sorted by time)?", ts.is_monotonic_increasing)
back = (ts.diff().dt.total_seconds() < 0).sum()
print(f"lines whose timestamp is earlier than previous line: {back:,}")
per_min = ts.dt.floor("min").value_counts().sort_index()
full_idx = pd.date_range(per_min.index.min(), per_min.index.max(), freq="min")
per_min = per_min.reindex(full_idx, fill_value=0)
print(f"minutes in span: {len(per_min):,}; minutes with 0 lines: {(per_min == 0).sum():,}")
print("lines/min describe:\n", per_min.describe(percentiles=[.01, .05, .5, .95, .99]).round(1).to_string())
# gaps: consecutive seconds with no lines
uniq_sec = ts.drop_duplicates().sort_values()
gaps = uniq_sec.diff().dt.total_seconds()
big = gaps[gaps > 60]
print(f"gaps > 60 s between consecutive lines: {len(big)}; largest gaps (s):")
for i in big.sort_values(ascending=False).head(8).index:
    print(f"   {uniq_sec.loc[i] - pd.Timedelta(seconds=gaps.loc[i])} -> {uniq_sec.loc[i]}  ({gaps.loc[i]:.0f} s)")
# bursts: minutes above median + 5*MAD
med = per_min.median()
mad = (per_min - med).abs().median()
thr = med + 5 * 1.4826 * mad
bursts = per_min[per_min > thr]
print(f"burst minutes (> median+5*1.4826*MAD = {thr:.0f} lines/min): {len(bursts)}")
print("top 10 busiest minutes:\n", per_min.sort_values(ascending=False).head(10).to_string())
per_hour = ts.dt.floor("h").value_counts().sort_index()
per_hour.to_csv(os.path.join(outdir, "lines_per_hour.csv"))

# ---------- levels / components ----------
lv = df["level"].value_counts()
print("\n== levels\n", pd.DataFrame({"n": lv, "pct": (100 * lv / N).round(4)}).to_string())
comp = df["component"].value_counts()
print("\n== components\n", pd.DataFrame({"n": comp, "pct": (100 * comp / N).round(3)}).to_string())
print("\n== component x level\n", pd.crosstab(df["component"], df["level"]).to_string())

# ---------- templates ----------
tc = df["template_id"].value_counts()
tdf = pd.DataFrame({"n": tc, "pct": (100 * tc / N).round(4)})
tdf["template"] = [tpl.get(i, "?") for i in tdf.index]
lvl_by_t = df.groupby("template_id", observed=True)["level"].agg(lambda s: ",".join(sorted(s.unique().astype(str))))
comp_by_t = df.groupby("template_id", observed=True)["component"].agg(lambda s: ",".join(sorted(s.unique().astype(str))))
tdf["levels"] = lvl_by_t
tdf["components"] = comp_by_t
tdf["cum_pct"] = tdf["pct"].cumsum().round(3)
print("\n== templates (count desc)\n", tdf.to_string())
tdf.to_csv(os.path.join(outdir, "template_counts.csv"))
print(f"distinct templates seen: {len(tc)}; templates covering 95% of lines: {(tdf['cum_pct'] < 95).sum() + 1}")
print(f"UNK (no template matched): {tc.get('UNK', 0)}")
if tc.get("UNK", 0):
    print(df.loc[df.template_id == "UNK", "content"].head(10).to_string())

# masked-variable template count, independent of the provided template list
mask = (df["content"].sample(500_000, random_state=0)
        .str.replace(r"blk_-?\d+", "<BLK>", regex=True)
        .str.replace(r"/?\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", regex=True)
        .str.replace(r"(/[\w.\-]+)+", "<PATH>", regex=True)
        .str.replace(r"\b\d+\b", "<NUM>", regex=True))
mvc = mask.value_counts()
print(f"\nregex-masked templates on 500k-line sample: {len(mvc)} distinct; top 25:\n{mvc.head(25).to_string()}")

# ---------- identifiers ----------
print("\n== identifiers")
print(f"distinct pids: {df['pid'].nunique():,}")
print(f"lines with block id: {df['block_id'].notna().sum():,} ({100 * df['block_id'].notna().mean():.3f}%)")
print(f"distinct block ids (first per line): {df['block_id'].nunique():,}")
print("n_blocks per line distribution:\n", df["n_blocks"].value_counts().sort_index().head(15).to_string())
lines_no_blk = df.loc[df.block_id.isna()]
print("lines without block id, by template:\n", lines_no_blk["template_id"].value_counts().head(10).to_string())
sample = df["content"].sample(2_000_000, random_state=1)
ips = sample.str.findall(r"\d+\.\d+\.\d+\.\d+")
all_ips = pd.Series([ip for l in ips for ip in l])
print(f"distinct IPv4 in 2M-line sample: {all_ips.nunique():,}")
ports = sample.str.findall(r"\d+\.\d+\.\d+\.\d+:(\d+)")
all_ports = pd.Series([p for l in ports for p in l])
print("top ports:\n", all_ports.value_counts().head(5).to_string(), "\n distinct ports:", all_ports.nunique())
# pid behaviour: how many lines / templates per pid; pid reuse
pid_lines = df["pid"].value_counts()
print("lines per pid describe:\n", pid_lines.describe(percentiles=[.5, .9, .99]).round(1).to_string())
print("top pids:\n", pd.DataFrame({"n": pid_lines.head(8),
      "components": df[df.pid.isin(pid_lines.head(8).index)].groupby("pid", observed=True)["component"].agg(lambda s: ",".join(s.unique().astype(str)))}).to_string())

# ---------- example raw lines ----------
print("\n== example raw lines per template")
for t in tdf.index:
    r = df.loc[df.template_id == t].iloc[0]
    print(f"{t}: {r.timestamp} pid={r.pid} {r.level} {r.component}: {r.content[:220]}")

# ---------- numeric fields ----------
print("\n== numeric values embedded in messages")
for t, rx in [("E6", r"of size (\d+)"), ("E9", r"of size (\d+)"), ("E26", r"size (\d+)")]:
    s = df.loc[df.template_id == t, "content"].str.extract(rx)[0].astype("float")
    print(f"{t} size: n={s.notna().sum():,} distinct={s.nunique():,} min={s.min():.0f} median={s.median():.0f} max={s.max():.0f} "
          f"share==67108864: {(s == 67108864).mean():.3f}")
pr = df.loc[df.template_id == "E11", "content"].str.extract(r"PacketResponder (\d+)")[0].value_counts()
print("PacketResponder index (E11):\n", pr.to_string())
paths = df.loc[df.template_id == "E22", "content"].str.extract(r"allocateBlock: (\S+)")[0]
print("allocateBlock path examples:\n", paths.drop_duplicates().head(6).to_string())
jobs = paths.str.extract(r"(job_\d+_\d+|task_\d+_\d+)")[0].str.replace("task_", "job_")
print(f"allocateBlock lines: {len(paths):,}; with job/task id: {jobs.notna().sum():,}; distinct jobs: {jobs.nunique():,}")
for t in ["E4", "E7", "E10", "E12", "E14", "E17", "E20"]:
    s = df.loc[df.template_id == t, "content"]
    if len(s):
        ex = s.str.extract(r"((?:java|javax)\.[\w.]+(?:Exception|Error)[^\n]{0,60})")[0]
        print(f"{t} ({len(s):,} lines) exception texts:\n", ex.str.replace(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", regex=True)
              .str.replace(r"\d+", "<N>", regex=True).value_counts().head(5).to_string())

# ---------- figure 1: volume per minute + levels ----------
warn_min = df.loc[df.level != "INFO", "timestamp"].dt.floor("min").value_counts().reindex(full_idx, fill_value=0)
fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(per_min.index, per_min.values, lw=0.6, color="#3b6ea8")
ax[0].axhline(thr, color="#c0392b", ls="--", lw=0.8, label=f"burst threshold (median+5·MAD = {thr:.0f})")
ax[0].set_ylabel("log lines per minute")
ax[0].set_title("HDFS_v1: total log volume per minute (all 11.2M lines)")
ax[0].legend(loc="upper right", fontsize=8)
ax[1].plot(warn_min.index, warn_min.values, lw=0.6, color="#d68910")
ax[1].set_ylabel("WARN lines / min")
ax[1].set_title("WARN lines per minute (the dataset has no ERROR or FATAL lines)")
ax[1].set_xlabel("time (2008-11-09 .. 2008-11-11)")
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig1_volume_per_minute.png"), dpi=130)
print("saved fig1")

# ---------- figure 2: template frequency (log scale) ----------
fig, ax = plt.subplots(figsize=(11, 5))
colors = ["#c0392b" if ("WARN" in str(l) or "ERROR" in str(l) or "FATAL" in str(l)) else "#3b6ea8" for l in tdf["levels"]]
ax.bar(range(len(tdf)), tdf["n"].values, color=colors)
ax.set_yscale("log")
ax.set_xticks(range(len(tdf)))
ax.set_xticklabels(tdf.index, rotation=90, fontsize=8)
ax.set_ylabel("number of lines (log scale)")
ax.set_xlabel("event template id (sorted by frequency)")
ax.set_title("HDFS_v1: lines per event template - head vs long tail (red = logged at WARN; no ERROR level exists)")
ax.set_ylim(1, tdf["n"].max() * 40)
for i, (n, p) in enumerate(zip(tdf["n"].values, tdf["pct"].values)):
    if True:
        ax.text(i, n * 1.15, f"{n:,}", ha="center", va="bottom", fontsize=6, rotation=90)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig2_template_frequency.png"), dpi=130)
print("saved fig2")
