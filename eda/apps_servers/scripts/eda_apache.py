"""EDA for Apache error log: mod_jk worker error storms, restarts, client probes.

usage: python3 -P scripts/eda_apache.py <processed_dir> <figures_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import PALETTE, GRAY, INK2, STATUS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 150)


def hdr(t):
    print("\n" + "=" * 8 + " " + t)


FAMILY = {
    "file_not_exist": "client: 404 file does not exist",
    "dir_index_forbidden": "client: directory index forbidden",
    "client_other": "client: other (script not found, bad URI ...)",
    "script_not_found": "client: other (script not found, bad URI ...)",
    "jk2_found_child": "mod_jk/jk2: child (re)initialisation",
    "workerenv_init_ok": "mod_jk/jk2: child (re)initialisation",
    "jk2_cant_find_child": "mod_jk/jk2: errors",
    "mod_jk_error_state": "mod_jk/jk2: errors",
    "mod_jk_child_init": "mod_jk/jk2: errors",
    "other": "server lifecycle (start/stop/restart)",
}


def main():
    proc, figdir = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(os.path.join(proc, "Apache.parquet")).sort_values("line_no").reset_index(drop=True)

    hdr("scale & span")
    print("lines", len(df), "timestamped", (~df.orphan_line).sum(), "orphan (no ts)", df.orphan_line.sum())
    print("first", df.ts.min(), "last", df.ts.max(), "span", df.ts.max() - df.ts.min())
    print("ts going backwards:", (df.ts.diff() < pd.Timedelta(0)).sum())
    daily = df.set_index("ts").resample("D").size()
    print("days in span", len(daily), "days with 0 lines", (daily == 0).sum(), "days with >=1", (daily > 0).sum())
    print("daily lines: median", daily[daily > 0].median(), "p95", daily.quantile(.95), "max", daily.max(), "on", daily.idxmax())
    print("top-10 days:\n", daily.sort_values(ascending=False).head(10).to_string())
    s = df.ts.sort_values().drop_duplicates()
    g = s.diff()
    big = g[g > pd.Timedelta(days=2)]
    print("gaps > 2 days:")
    for i, v in big.items():
        print("   ", s.loc[i] - v, "->", s.loc[i], "(", v, ")")
    print("monthly lines:\n", df.set_index("ts").resample("MS").size().to_string())
    print("hour-of-day (timestamped lines):", df[~df.orphan_line].groupby(df.ts.dt.hour).size().to_dict())

    hdr("levels & events")
    print(df.level.value_counts(dropna=False).to_string())
    print(pd.crosstab(df.event, df.level.fillna("(orphan)")).to_string())

    hdr("templates")
    vc = df.template.value_counts()
    print("regex-masked templates:", len(vc), "| seen once:", (vc == 1).sum())
    cum = vc.cumsum() / vc.sum()
    print("top-5 cover %.1f%%, top-10 %.1f%%" % (100 * cum.iloc[4], 100 * cum.iloc[9]))
    print(vc.head(25).to_string())

    hdr("server lifecycle events")
    life = df[df.content.str.contains("resuming normal operations|Graceful restart|caught SIGTERM|still did not exit|Shutting down|SIGKILL", regex=True)]
    print(life.assign(t=life.template.str.slice(0, 70)).groupby("t").size().to_string())
    starts = df[df.content.str.contains("resuming normal operations")].ts
    print("server (re)starts:", len(starts), "| graceful restarts:", df.content.str.contains("Graceful restart").sum())
    print("start times:", [str(t) for t in starts.head(45)])
    sigterm = df[df.content.str.contains("still did not exit")]
    print("'child still did not exit, sending SIGTERM' lines:", len(sigterm), "on days:",
          sigterm.ts.dt.date.value_counts().sort_index().to_dict())

    hdr("mod_jk / jk2 worker errors")
    jk = df[df.event.isin(["jk2_found_child", "workerenv_init_ok", "mod_jk_error_state", "jk2_cant_find_child", "mod_jk_child_init"])]
    print(jk.event.value_counts().to_string())
    print("error state codes:", df.loc[df.event == "mod_jk_error_state", "event_arg"].astype(int).value_counts().sort_index().to_dict())
    m = jk.set_index("ts").event.groupby(pd.Grouper(freq="min")).size()
    m = m[m > 0]
    print("minutes with any jk line:", len(m), "| lines per such minute: median", m.median(), "p95", m.quantile(.95), "max", m.max())
    es = df[df.event == "mod_jk_error_state"].set_index("ts").resample("min").size()
    es = es[es > 0]
    print("minutes with >=1 error-state line:", len(es), "| >=5:", (es >= 5).sum(), "| >=10:", (es >= 10).sum(), "| max", es.max(), "at", es.idxmax())
    # storms: consecutive error-state lines with gaps < 5 min
    e = df[df.event == "mod_jk_error_state"].ts
    sid = (e.diff() > pd.Timedelta(minutes=5)).cumsum()
    st = e.groupby(sid.values).agg(["min", "max", "size"])
    st["minutes"] = ((st["max"] - st["min"]).dt.total_seconds() / 60).round(1)
    st = st.sort_values("size", ascending=False)
    print("error-state episodes (gap>5min splits):", len(st), "| episodes with >=20 lines:", (st["size"] >= 20).sum())
    print(st.head(12).to_string())
    # composition of the biggest storm
    top = st.iloc[0]
    win = df[(df.ts >= top["min"] - pd.Timedelta(minutes=2)) & (df.ts <= top["max"] + pd.Timedelta(minutes=2))]
    print("biggest storm composition:", win.event.value_counts().to_dict())
    print("biggest storm first 14 lines:")
    print(win[["ts", "level", "content"]].head(14).to_string())

    # how does an "init burst" look: ratio found_child : init_ok : error_state per hour
    hj = jk.pivot_table(index=pd.Grouper(key="ts", freq="h"), columns="event", values="line_no", aggfunc="size").fillna(0)
    hj = hj[hj.sum(axis=1) > 0]
    print("hours with jk activity:", len(hj))
    print("corr between hourly counts:\n", hj.corr().round(2).to_string())
    print("error_state / found_child overall ratio %.2f" % (
        (df.event == "mod_jk_error_state").sum() / (df.event == "jk2_found_child").sum()))

    hdr("metric-like: child process churn & scoreboard slots")
    fc = df[df.event == "jk2_found_child"].copy()
    fc["child_pid"] = fc.event_arg.astype(int)
    fc["slot"] = fc.content.str.extract(r"slot (\d+)", expand=False).astype(int)
    print("child pids: n", len(fc), "distinct", fc.child_pid.nunique(), "slot range", fc.slot.min(), "-", fc.slot.max())
    print("slot distribution:", fc.slot.value_counts().sort_index().to_dict())
    print("children spawned per day: median", fc.set_index("ts").resample("D").size().median(),
          "max", fc.set_index("ts").resample("D").size().max())
    # spawn bursts: how many children found within the same second
    burst = fc.groupby(fc.ts).size()
    print("children per same-second burst: distribution", burst.value_counts().sort_index().to_dict())

    hdr("restart precursor check")
    rows = []
    for t in starts:
        pre = df[(df.ts >= t - pd.Timedelta(hours=1)) & (df.ts < t)]
        base = df[(df.ts >= t - pd.Timedelta(hours=25)) & (df.ts < t - pd.Timedelta(hours=1))]
        rows.append((t, (pre.event == "mod_jk_error_state").sum(), (pre.event == "jk2_cant_find_child").sum(),
                     pre.content.str.contains("still did not exit").sum(),
                     round((base.event == "mod_jk_error_state").sum() / 24, 2)))
    rp = pd.DataFrame(rows, columns=["restart", "err_state_1h_before", "cant_find_1h_before", "sigterm_1h_before", "err_state_per_h_baseline"])
    print(rp.to_string())

    hdr("restart schedule (normal spikes) and the Nov-Dec 2005 incident timeline")
    print("restart weekday:", starts.dt.day_name().value_counts().to_dict(), "| hour:", starts.dt.hour.value_counts().to_dict())
    print("SIGTERM bursts (minute -> lines):", sigterm.groupby(sigterm.ts.dt.floor("min")).size().to_dict())
    w = df[(df.ts >= "2005-11-12") & (df.ts < "2005-12-09")]
    t = w.pivot_table(index=w.ts.dt.date, columns="event", values="line_no", aggfunc="size").fillna(0).astype(int)
    t = t.reindex(columns=["jk2_found_child", "mod_jk_error_state", "jk2_cant_find_child", "file_not_exist"], fill_value=0)
    t["sigterm_warn"] = w.groupby(w.ts.dt.date).content.apply(lambda x: x.str.contains("still did not exit").sum())
    t["restarts"] = w.groupby(w.ts.dt.date).content.apply(lambda x: x.str.contains("resuming normal operations").sum())
    print(t.to_string())

    hdr("client-side errors (404/403 probes)")
    cl = df.dropna(subset=["client_ip"])
    print("client error lines", len(cl), "distinct client IPs", cl.client_ip.nunique())
    print("top client IPs:\n", cl.client_ip.value_counts().head(10).to_string())
    paths = df.loc[df.event == "file_not_exist", "content"].str.extract(r"File does not exist: (\S+)", expand=False)
    print("top missing paths:\n", paths.value_counts().head(15).to_string())
    sn = df.loc[df.event == "client_other", "content"].str.extract(r"script not found or unable to stat: (\S+)", expand=False).dropna()
    print("script-not-found targets:\n", sn.value_counts().head(10).to_string())
    probes = df.content.str.contains(r"cmd\.exe|root\.exe|default\.ida|URI too long|awstats|xmlrpc|phpmyadmin|MSADC|_vti_bin", case=False, regex=True)
    print("worm/scanner probe lines (cmd.exe, default.ida, awstats, xmlrpc, phpmyadmin ...):", probes.sum())
    cld = cl.set_index("ts").resample("D").size()
    print("client errors per day: median", cld.median(), "max", cld.max(), "on", cld.idxmax())
    top_ip_day = cl[cl.ts.dt.date == cld.idxmax().date()].client_ip.value_counts().head(3)
    print("   top IPs that day:", top_ip_day.to_dict())

    hdr("orphan 'script not found' lines (no timestamp)")
    o = df[df.orphan_line]
    runs = (o.line_no.diff() != 1).cumsum()
    print("orphan runs:", runs.nunique(), "| run length max", o.groupby(runs.values).size().max())
    print("orphans per month (by inherited ts):", o.set_index("ts").resample("MS").size().to_dict())

    hdr("example raw lines")
    for ev in ["jk2_found_child", "workerenv_init_ok", "mod_jk_error_state", "jk2_cant_find_child", "mod_jk_child_init",
               "file_not_exist", "dir_index_forbidden"]:
        r = df[df.event == ev].iloc[0]
        print(f"[{ev}] [{r.ts:%a %b %d %H:%M:%S %Y}] [{r.level}] {r.content}")
    for pat in ["still did not exit", "resuming normal operations", "Graceful restart", "cmd.exe", "URI too long"]:
        r = df[df.content.str.contains(pat, regex=False)].iloc[0]
        print(f"[{pat}] [{r.ts:%a %b %d %H:%M:%S %Y}] [{r.level}] {r.content}")

    # ------------------------------------------------------------ figure
    common.set_style()
    df["family"] = df.event.map(FAMILY)
    fams = ["client: 404 file does not exist", "client: directory index forbidden", "client: other (script not found, bad URI ...)",
            "mod_jk/jk2: child (re)initialisation", "mod_jk/jk2: errors", "server lifecycle (start/stop/restart)"]
    piv = df.pivot_table(index=pd.Grouper(key="ts", freq="D"), columns="family", values="line_no", aggfunc="size").fillna(0)
    piv = piv.reindex(columns=fams, fill_value=0)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1.15, 1]})
    colors = [PALETTE[0], PALETTE[2], PALETTE[6], PALETTE[3], PALETTE[7], GRAY]
    bottom = np.zeros(len(piv))
    for f, c in zip(fams, colors):
        ax1.bar(piv.index, piv[f].values, bottom=bottom, width=1, color=c, label=f, linewidth=0, align="edge")
        bottom += piv[f].values
    for t in starts:
        ax1.axvline(t, color=INK2, lw=0.5, alpha=0.35, zorder=0)
    ax1.set_ylabel("lines / day")
    ax1.set_title("Daily error-log volume by message family (thin vertical lines = Apache (re)starts)", fontsize=10)
    ax1.legend(loc="upper left", ncol=2)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    # zoom on biggest storm day
    day = top["min"].normalize()
    zd = df[(df.ts >= day) & (df.ts < day + pd.Timedelta(days=1))]
    zp = zd.pivot_table(index=pd.Grouper(key="ts", freq="10min"), columns="event", values="line_no", aggfunc="size").fillna(0)
    zp = zp.reindex(pd.date_range(day, day + pd.Timedelta(days=1), freq="10min", inclusive="left"), fill_value=0)
    for ev, c, lab in [("jk2_found_child", PALETTE[3], "jk2_init() Found child N in scoreboard slot S"),
                       ("mod_jk_error_state", PALETTE[7], "mod_jk child workerEnv in error state N"),
                       ("jk2_cant_find_child", PALETTE[6], "jk2_init() Can't find child N in scoreboard"),
                       ("file_not_exist", PALETTE[0], "[client IP] File does not exist")]:
        if ev in zp:
            ax2.plot(zp.index, zp[ev].values, color=c, label=lab, lw=1.6)
    ax2.set_ylabel("lines / 10 min")
    ax2.set_title(f"Zoom: {day:%a %d %b %Y}, the day of the largest mod_jk error-state storm", fontsize=10)
    ax2.legend(loc="upper left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    common.suptitle(fig, "Apache error log: worker (mod_jk) storms come with child re-spawning, not with client traffic",
                    "Error log only (no access log): no request counts or response times. 'error' level is dominated by harmless 404s.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(figdir, "02_apache_daily_families_and_storm.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
