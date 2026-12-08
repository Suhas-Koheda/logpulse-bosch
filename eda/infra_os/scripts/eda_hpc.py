"""EDA for the LANL HPC log (parsed parquet).

Usage (from eda/infra_os/):
  python3 -P scripts/eda_hpc.py /home/sinha/code/bosch/data/processed/HPC.parquet figures/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import print_header, template_stats  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 150)
pd.set_option("display.max_rows", 200)
rng = np.random.default_rng(0)


def categorize(d):
    c = pd.Series("other", index=d.index)
    comp, st, txt = d["component"], d["state"], d["content"]
    rules = [
        ("link_interval_expired(noise)", txt.eq("Linkerror event interval expired")),
        ("link_error", (comp == "switch_module") & st.isin(["error", "bcast-error"])
         & txt.str.contains(r"Link error|link errors remain|Link in reset", regex=True)),
        ("node_not_responding", comp.isin(["node", "domain", "tserver"]) & txt.isin(["not responding", "not-responding"])),
        ("hw_unavailable", st.eq("state_change.unavailable")),
        ("net_niff_down", st.eq("net.niff.down")),
        ("psu_failure", st.eq("psu")),
        ("temp_threshold", st.eq("temphigh")),
        ("gige_temp_critical", (comp == "gige") & txt.eq("critical")),
        ("power_control_problem", st.eq("control") & txt.str.contains("problem")),
        ("fan_failure", st.eq("fan.failed") | txt.str.startswith("fan failure")),
        ("fs_panic", st.eq("fdmn.panic")),
        ("fs_full", st.eq("fdmn.full")),
        ("fs_not_served", st.isin(["clusterfilesystem.not_served", "clusterfilesystem.no_server"])),
        ("boot/halt_error", (comp == "action") & st.eq("error")),
        ("boot_cmd_abort/fail", (comp == "boot_cmd") & st.isin(["abort", "error"])),
        ("resourcemgmt_fail", comp.eq("resourcemgmtdaeomon")),
        ("domain_inconsistent", txt.str.startswith("inconsistent nodesets")),
    ]
    for name, m in rules:
        c[m & (c == "other")] = name
    return c


def main():
    src, figdir = sys.argv[1], sys.argv[2]
    d0 = pd.read_parquet(src)

    print_header("1. FORMAT / QUIRKS")
    print(f"records: {len(d0)}  (wc -l reports 433,489: last line has no trailing newline)")
    print("quirk counts:", d0["quirk"].value_counts().to_dict())
    print("example 4-token header line:", d0[d0.quirk == "4tok"].iloc[0][["log_id", "node", "component", "state", "epoch", "content"]].to_dict())
    print("example bad-time lines:")
    print(d0[d0.quirk.str.contains("bad_time")][["line_no", "log_id", "node", "component", "state", "content"]].head(4).to_string())
    raw = d0.sort_values("line_no")
    print(f"raw file is NOT time ordered: {(raw.epoch.diff() < 0).mean():.1%} of lines have an earlier time than the line before")
    print(f"log_id unique values: {d0.log_id.nunique()} of {len(d0)} (log_id is not a unique key)")
    dup_cols = ["log_id", "node", "component", "state", "epoch", "flag", "content"]
    print(f"exact duplicate records: {d0.duplicated(dup_cols).sum()}")

    d = d0[d0.ts.notna()].copy()
    d["cat"] = categorize(d)
    d["ntype"] = d["node"].str.replace(r"\d+", "N", regex=True)

    print_header("2. SCALE / TIME")
    print(f"time span {d.ts.min()} .. {d.ts.max()} = {(d.ts.max() - d.ts.min()).days} days (epoch seconds, shown as UTC)")
    day = d.set_index("ts").resample("D").size()
    print(f"calendar days {len(day)}, days with zero lines {(day == 0).sum()}, median lines/day {day.median():.0f}, "
          f"p95 {day.quantile(.95):.0f}, max {day.max()} on {day.idxmax().date()}")
    z = (day == 0).astype(int)
    runs = (z.diff() != 0).cumsum()
    gaps = sorted([(day[runs == r].index.min().date(), int((runs == r).sum())) for r in runs[z == 1].unique()],
                  key=lambda x: -x[1])
    print("longest gaps (start, days):", gaps[:6], f"... number of gaps >=2 days: {sum(g[1] >= 2 for g in gaps)}")
    g3 = [g for g in gaps if g[1] == 3]
    print(f"3-day gaps: {len(g3)}, weekday of first missing day:",
          pd.Series([pd.Timestamp(g[0]).day_name() for g in g3]).value_counts().to_dict())
    print("lines per month:\n", d.set_index("ts").resample("MS").size().to_string())
    dow = d.ts.dt.dayofweek.value_counts().sort_index()
    print("day-of-week (0=Mon):", dow.to_dict())
    print("hour-of-day (UTC):", d.ts.dt.hour.value_counts().sort_index().to_dict())
    print("top-10 days:\n", day.sort_values(ascending=False).head(10).to_string())

    print_header("3. ENTITIES / COMPONENTS / STATES / FLAG")
    print(f"distinct node field values: {d.node.nunique()}")
    print("node-name families:", d.ntype.value_counts().head(12).to_dict())
    print("families -> number of distinct names:", d.groupby("ntype").node.nunique().sort_values(ascending=False).head(10).to_dict())
    print("component:", d.component.value_counts().to_dict())
    print("state:", d.state.value_counts().to_dict())
    print("flag:", d.flag.value_counts().to_dict())
    print("flag by state (states where flag != 1):")
    ct = pd.crosstab(d.state, d.flag)
    print(ct[(ct.get(-1, 0) > 0) | (ct.get(0, 0) > 0)].to_string())
    num = d[d.node.str.fullmatch(r"\d+")]
    print(f"purely numeric 'node' values: {num.node.nunique()} distinct, {len(num)} lines, components "
          f"{num.component.value_counts().to_dict()} -> for *_cmd records the node field is a command id")
    print("node status values:", d[(d.component == "node") & (d.state == "status")].content.value_counts().to_dict())

    print_header("4. TEMPLATES (regex-masked)")
    stats, top = template_stats(d.template)
    print(stats)
    print(top.to_string())

    print_header("5. INCIDENT CATEGORIES")
    cat = d.cat.value_counts()
    print(cat.to_string())
    for c in ["node_not_responding", "hw_unavailable", "net_niff_down", "psu_failure", "temp_threshold",
              "gige_temp_critical", "power_control_problem", "fs_panic", "boot/halt_error", "fan_failure",
              "resourcemgmt_fail"]:
        x = d[d.cat == c]
        h = x.set_index("ts").resample("h").size()
        print(f"\n[{c}] n={len(x)} nodes={x.node.nunique()} days_active={x.ts.dt.date.nunique()} "
              f"max/hour={h.max()} at {h.idxmax()} top nodes={x.node.value_counts().head(4).to_dict()}")
        ex = x.iloc[len(x) // 2]
        print(f"   e.g. line {ex.line_no}: {ex.log_id} {ex.node} {ex.component} {ex.state} {int(ex.epoch)} {ex.flag} {ex.content}  [{ex.ts}]")

    # node status state machine
    s = d[(d.component == "node") & (d.state == "status")].sort_values(["node", "ts", "line_no"]).copy()
    s["prev"] = s.groupby("node").content.shift()
    print("\nnode status transitions (rows=previous, cols=new):")
    print(pd.crosstab(s.prev, s.content).to_string())
    onset = s[(s.content == "not responding") & (s.prev != "not responding")].copy()
    per_min = onset.groupby(onset.ts.dt.floor("min")).node.nunique()
    onset["burst"] = onset.ts.dt.floor("min").map(per_min)
    print(f"\n'not responding' onsets: {len(onset)} on {onset.node.nunique()} nodes")
    print("onsets by size of same-minute burst (distinct nodes):",
          pd.cut(onset.burst, [0, 1, 2, 10, 50, 1000]).value_counts().sort_index().to_dict())
    print("largest same-minute 'not responding' bursts:\n", per_min.sort_values(ascending=False).head(10).to_string())

    # time to recover: not responding onset -> next running
    s["next_running_ts"] = s.where(s.content == "running").groupby(s.node)["ts"].transform(lambda x: x.bfill())
    rec = s.loc[onset.index]
    dt = (rec.next_running_ts - rec.ts).dt.total_seconds() / 3600
    print("hours from 'not responding' onset to next 'running' on same node:", dt.describe().round(2).to_dict())

    print_header("6. CASCADE / CORRELATION")
    # domain -> node membership from boot_cmd 'Targeting domains' lines
    tg = d[d.content.str.startswith("Targeting domains")]
    mem = tg.content.str.extract(r"domains:(node-D\d+)\s*and nodes:node-\[?(\d+)(?:-(\d+))?")
    mem.columns = ["domain", "lo", "hi"]
    mem = mem.dropna(subset=["domain"])
    mem["hi"] = mem.hi.fillna(mem.lo)
    dom = {}
    for r in mem.itertuples():
        for n in range(int(r.lo), int(r.hi) + 1):
            dom.setdefault(f"node-{n}", set()).add(r.domain)
    multi = {k: v for k, v in dom.items() if len(v) > 1}
    print(f"node->domain membership learnt from {len(tg)} 'Targeting domains' lines: {len(dom)} nodes mapped, "
          f"{len(multi)} nodes seen in >1 domain")
    dmap = {k: sorted(v)[0] for k, v in dom.items()}
    print("nodes per domain:", pd.Series(dmap).value_counts().sort_index().to_dict())
    onset["domain"] = onset.node.map(dmap)
    big = per_min.sort_values(ascending=False).head(5).index
    for t in big:
        o = onset[onset.ts.dt.floor("min") == t]
        w = d[(d.ts >= t - pd.Timedelta("30min")) & (d.ts < t)]
        print(f"\nburst {t}: {o.node.nunique()} nodes, domains {o.domain.value_counts().to_dict()}")
        w3 = d[(d.ts >= t - pd.Timedelta("3h")) & (d.ts < t + pd.Timedelta("1min"))]
        print(f"   admin halt/shutdown commands in previous 3h: {(w3.content.str.startswith('halt') | (w3.component == 'shutdown_cmd')).sum()}; "
              f"switch PSU-status/power-control lines in previous 30 min: "
              f"{(w3[w3.ts >= t - pd.Timedelta('30min')].state.isin(['psu', 'control']) & w3.node.str.startswith('Interconnect')).sum()}")
        print("   events in the 30 min before (category counts):", w.cat.value_counts().head(6).to_dict())
    # small (1-2 node) episodes: same-domain clustering
    small = onset[onset.burst <= 2]
    print(f"\nisolated onsets (<=2 nodes in the minute): {len(small)}")

    # alt0 unavailable vs NIFF down on same node: cross-component link
    un = d[d.cat == "hw_unavailable"]
    nd = d[d.cat == "net_niff_down"]
    un_alt = un[un.content.str.contains('042alt0')]
    m = pd.merge_asof(un_alt.sort_values("ts")[["ts", "node"]], nd.sort_values("ts")[["ts", "node"]].rename(columns={"ts": "ts_niff"}),
                      left_on="ts", right_on="ts_niff", by="node", direction="nearest", tolerance=pd.Timedelta("10min"))
    print(f"\n'alt0 unavailable' events with a NIFF-down on the same node within +-10 min: "
          f"{m.ts_niff.notna().sum()} of {len(m)}")
    lag = (m.ts_niff - m.ts).dt.total_seconds().dropna()
    print("   lag NIFF-down minus unavailable (s):", lag.describe().round(1).to_dict())

    print_header("7. PRECURSORS")
    warn_cats = ["psu_failure", "temp_threshold", "net_niff_down", "hw_unavailable", "power_control_problem",
                 "fan_failure", "boot/halt_error"]
    wd = d[d.cat.isin(warn_cats)]
    by_node = {n: g.ts.values for n, g in wd.groupby("node")}
    amb = d[d.content.str.fullmatch(r"ambient=\d+")].copy()
    amb["v"] = amb.content.str.extract(r"(\d+)")[0].astype(float)
    amb_by = {n: g for n, g in amb.groupby("node")}

    def count_before(node, t, hours):
        a = by_node.get(node)
        if a is None:
            return 0
        lo = np.datetime64(t - pd.Timedelta(hours=hours))
        return int(((a >= lo) & (a < np.datetime64(t))).sum())

    tmin, tmax = d.ts.min(), d.ts.max()
    for H in [1, 24]:
        pre = np.array([count_before(r.node, r.ts, H) for r in small.itertuples()])
        # control: same nodes, random times
        ctrl = []
        for r in small.itertuples():
            t = tmin + (tmax - tmin) * rng.random()
            ctrl.append(count_before(r.node, t, H))
        ctrl = np.array(ctrl)
        print(f"window {H:>2}h before isolated 'not responding' onsets: mean warn events {pre.mean():.3f}, "
              f"share with >=1: {(pre > 0).mean():.1%} | random-time control: mean {ctrl.mean():.3f}, share {(ctrl > 0).mean():.1%}")

    # temperature before psu failures (same node)
    psu = d[d.cat == "psu_failure"].copy()
    psu["amb_at_fail"] = psu.content.str.extract(r"ambient=(\d+)")[0].astype(float)
    print(f"ambient on psu-failure lines: mean {psu.amb_at_fail.mean():.2f} vs all ambient readings mean {amb.v.mean():.2f} "
          f"(median {psu.amb_at_fail.median()} vs {amb.v.median()})")
    print(f"psu failures: {len(psu)} lines on {psu.node.nunique()} nodes; top {psu.node.value_counts().head(5).to_dict()}")
    rows = []
    for r in psu.drop_duplicates(["node"]).itertuples():  # first psu failure per node
        g = amb_by.get(r.node)
        if g is None:
            continue
        b = g[(g.ts < r.ts) & (g.ts >= r.ts - pd.Timedelta("7D"))]
        base = g[g.ts < r.ts - pd.Timedelta("7D")]
        if len(b) >= 3 and len(base) >= 3:
            rows.append((r.node, base.v.mean(), b.v.mean(), len(b)))
    if rows:
        rr = pd.DataFrame(rows, columns=["node", "baseline", "last7d", "n7d"])
        print(f"first psu failure per node with ambient history: {len(rr)} nodes; mean ambient baseline {rr.baseline.mean():.2f} "
              f"-> last 7 days before failure {rr.last7d.mean():.2f}; nodes where last7d > baseline: {(rr.last7d > rr.baseline).sum()}")

    # system-level: before the 5 biggest cascades, hourly warn rate vs overall
    hourly = wd.set_index("ts").resample("h").size()
    print(f"system hourly warn-event rate: median {hourly.median():.1f}, mean {hourly.mean():.2f}")
    for t in big:
        w6 = hourly[(hourly.index >= t - pd.Timedelta("6h")) & (hourly.index < t.floor("h"))]
        print(f"   6h before cascade {t}: hourly warn counts {w6.tolist()}")

    print_header("7b. CASE STUDY: 2005-03-26 power/thermal incident (30-min bins)")
    w = d[(d.ts >= "2005-03-26 00:00") & (d.ts < "2005-03-26 11:00")].copy()
    w["amb"] = w.content.str.extract(r"ambient=(\d+)")[0].astype(float)
    w["swC"] = w.content.str.extract(r"\((\d+)C\)")[0].astype(float)
    g = w.groupby(w.ts.dt.floor("30min"))
    cs = pd.DataFrame({"lines": g.size(), "ambient_mean": g.amb.mean().round(1), "ambient_max": g.amb.max(),
                       "psu_fail(node)": g.cat.apply(lambda x: (x == "psu_failure").sum()),
                       "switch_PSU_status": g.apply(lambda x: (x.content.str.startswith("PSU status")).sum()),
                       "not_responding": g.cat.apply(lambda x: (x == "node_not_responding").sum()),
                       "temp_threshold": g.cat.apply(lambda x: (x == "temp_threshold").sum()),
                       "switch_temp_max_C": g.swC.max()})
    print(cs.to_string())
    print("raw lines around the cascade:")
    for ln in w[(w.ts >= "2005-03-26 09:05:00") & (w.ts <= "2005-03-26 09:10:00")].sort_values("ts").head(16).itertuples():
        print(f"   {ln.log_id} {ln.node} {ln.component} {ln.state} {int(ln.epoch)} {ln.flag} {ln.content}   [{ln.ts}]")
    for ln in w[w.cat.isin(["temp_threshold", "psu_failure"])].sort_values("ts").iloc[[0, 1, 5, -1]].itertuples():
        print(f"   {ln.log_id} {ln.node} {ln.component} {ln.state} {int(ln.epoch)} {ln.flag} {ln.content}   [{ln.ts}]")

    print_header("8. METRIC-LIKE SIGNALS")
    print(f"node ambient temperature: {len(amb)} readings from {amb.node.nunique()} nodes, "
          f"range {amb.v.min():.0f}-{amb.v.max():.0f} C, mean {amb.v.mean():.1f}")
    per_day = amb.set_index("ts").v.resample("D").mean().dropna()
    print(f"   days with readings {len(per_day)}; daily mean range {per_day.min():.1f}-{per_day.max():.1f}")
    th = d[d.cat == "temp_threshold"].content.str.extract(r"(\d+)C|ambient=(\d+)")
    thv = th[0].fillna(th[1]).astype(float)
    print(f"switch temperature threshold lines: {len(thv)}, values {thv.min():.0f}-{thv.max():.0f} C, "
          f"on {d[d.cat == 'temp_threshold'].node.nunique()} switches")
    fan = d[d.content.str.startswith("Fan speeds")].copy()
    vals = fan.content.str.extract(r"\(\s*(.*?)\s*\)")[0].str.split()
    fan["n_missing"] = vals.map(lambda v: sum(x == "****" for x in v))
    fv = vals.map(lambda v: [float(x) for x in v if x != "****"])
    allv = np.concatenate(fv.values)
    print(f"fan-speed lines: {len(fan)} from nodes {fan.node.value_counts().to_dict()}; lines with a missing (****) fan: "
          f"{(fan.n_missing > 0).sum()}; rpm median {np.median(allv):.0f}, p1 {np.percentile(allv, 1):.0f}, p99 {np.percentile(allv, 99):.0f}, max {allv.max():.0f}")
    print("   examples:", fan.content.iloc[[0, len(fan) // 2, -1]].tolist())
    gige = d[d.component == "gige"]
    print("gige switch temperature status counts by switch:\n", pd.crosstab(gige.node, gige.content).to_string())
    print(f"psu failure lines carry ambient=NN too ({psu.amb_at_fail.notna().sum()} values)")

    # ------------------------------------------------------------------ figures
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax = axes[0]
    ax.semilogy(day.index, day.values + 1, lw=0.8, color="#4a5a75")
    ax.set_ylabel("lines/day (+1, log)")
    ax.set_title("HPC (LANL): daily log volume, 2003-07 to 2006-04 (note 4-month gap in late 2003)")
    ax = axes[1]
    for c, col in [("node_not_responding", "#c0392b"), ("hw_unavailable", "#e67e22"), ("net_niff_down", "#2471a3"),
                   ("psu_failure", "#7d3c98"), ("temp_threshold", "#117a65")]:
        x = d[d.cat == c].set_index("ts").resample("W").size()
        ax.plot(x.index, x.values, lw=1, label=c, color=col)
    ax.set_yscale("symlog")
    ax.set_ylabel("events/week (symlog)")
    ax.legend(fontsize=8, ncol=5, loc="upper right")
    ax.set_title("Weekly counts of failure-type events (unsupervised categories)")
    ax = axes[2]
    pm = per_min[per_min >= 1]
    ax.scatter(pm.index, pm.values, s=6, color="#c0392b", alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("nodes going 'not responding'\nin the same minute")
    ax.set_title("Cascades: most 'not responding' onsets come in cluster-wide bursts (top: 256 nodes in 1 minute)")
    ax.set_xlabel("time (UTC)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "hpc_volume_incidents.png"), dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    bins = np.arange(21.5, 48.5, 1)
    ax.hist(amb.v, bins=bins, density=True, alpha=0.6, label=f"all ambient readings (n={len(amb)})", color="#4a5a75")
    ax.hist(psu.amb_at_fail.dropna(), bins=bins, density=True, alpha=0.6, label=f"at psu failure (n={len(psu)})", color="#c0392b")
    ax.set_xlabel("node ambient temperature (C)")
    ax.set_ylabel("density")
    ax.set_title("Node ambient temperature")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(per_day.index, per_day.values, lw=0.8, color="#117a65")
    ax.set_title("Daily mean node ambient temp")
    ax.set_ylabel("C")
    ax.tick_params(axis="x", rotation=30)
    ax = axes[2]
    fan_ok = fan[fan.n_missing == 0]
    f6 = pd.DataFrame(fan.content.str.extract(r"\(\s*(.*?)\s*\)")[0].str.split().tolist(), index=fan.index)
    f6 = f6.replace("****", np.nan).astype(float)
    f6.index = fan.ts
    for col in f6.columns:
        ax.plot(f6.index, f6[col], lw=0.4, label=f"fan{col}")
    ax.set_yscale("log")
    ax.set_title("Interconnect-0N00 fan speeds (**** = missing)")
    ax.set_ylabel("rpm (log)")
    ax.legend(fontsize=7, ncol=3)
    ax.tick_params(axis="x", rotation=30)
    fig.suptitle("HPC: metric-like values embedded in log messages")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "hpc_metrics.png"), dpi=110)
    plt.close(fig)
    print("\nfigures written")


if __name__ == "__main__":
    main()
