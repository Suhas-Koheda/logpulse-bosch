"""EDA for the Linux syslog (/var/log/messages) dataset (parsed parquet).

Usage (from eda/infra_os/):
  python3 -P scripts/eda_linux.py data/processed/Linux.parquet figures/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import print_header, robust_z, template_stats  # noqa: E402

pd.set_option("display.width", 230)
pd.set_option("display.max_colwidth", 150)
pd.set_option("display.max_rows", 300)


def raw_line(r):
    pid = f"[{r.pid}]" if pd.notna(r.pid) else ""
    return f"{r.month} {r.day:>2} {r.time} {r.host} {r.component}{pid}: {r.content}"


def main():
    src, figdir = sys.argv[1], sys.argv[2]
    d = pd.read_parquet(src)

    print_header("1. FORMAT / QUIRKS")
    print("example lines (reconstructed from parsed fields):")
    for i in [0, 9000, 20000]:
        print("   " + raw_line(d.sort_values("line_no").iloc[i]))
    print("hosts:", d.host.value_counts().to_dict(), "-> single machine; there is no severity/level field")
    emb = d.content.str.extract(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (\w{3}) +(\d+) [\d:]{8} (\d{4})").dropna()
    print("embedded full dates used to infer the missing year:",
          emb.drop_duplicates().assign(k=lambda x: x[0] + " " + x[2]).k.drop_duplicates().tolist())
    raw = d.sort_values("line_no")
    print(f"lines whose timestamp is earlier than the previous line: {(raw.ts.diff().dt.total_seconds() < 0).sum()}")
    print(f"lines without a [pid]: {d.pid.isna().sum()}; empty component: {(d.component == '').sum()}")

    print_header("2. SCALE / TIME")
    print(f"lines {len(d)}; span {d.ts.min()} .. {d.ts.max()} = {(d.ts.max() - d.ts.min()) / pd.Timedelta('1D'):.1f} days")
    day = d.set_index("ts").resample("D").size()
    print(f"days {len(day)}; zero-line days {(day == 0).sum()}; median/day {day.median()}, mean {day.mean():.1f}, max {day.max()} on {day.idxmax().date()}")
    print("lines per month:", {k.strftime('%Y-%m'): int(v) for k, v in d.set_index('ts').resample('MS').size().items()})
    print("hour-of-day:", d.ts.dt.hour.value_counts().sort_index().to_dict())
    print("day-of-week (0=Mon):", d.ts.dt.dayofweek.value_counts().sort_index().to_dict())
    z = robust_z(day)
    print("days with robust z > 5 (volume anomalies):", {str(k.date()): int(day[k]) for k in z[z > 5].index})

    print_header("3. COMPONENTS (process names)")
    print(d.component_base.value_counts().head(25).to_dict())

    print_header("4. TEMPLATES")
    stats, top = template_stats(d.template)
    print(stats)
    print(top.to_string())
    stats2, _ = template_stats(d[~d.content.str.startswith("Out of Memory")].template)
    print("without the OOM storm lines:", stats2)

    print_header("5a. PERIODIC / NORMAL PATTERNS")
    sl = d[d.component.str.startswith("syslogd") & d.content.str.startswith("restart")]
    print(f"syslogd 'restart.' lines: {len(sl)}; weekday {sl.ts.dt.day_name().value_counts().to_dict()}; "
          f"hour {sl.ts.dt.hour.value_counts().to_dict()}")
    lr = d[d.component_base == "logrotate"]
    print(f"logrotate lines: {len(lr)} ({lr.content.value_counts().head(2).to_dict()}); hour {lr.ts.dt.hour.value_counts().head(3).to_dict()}")
    su = d[d.component_base == "su(pam_unix)"]
    user_pattern = r"user (\w+)"
    print(f"su sessions: {len(su)}; users {su.content.str.extract(user_pattern)[0].value_counts().head(4).to_dict()}; "
          f"hour {su.ts.dt.hour.value_counts().head(3).to_dict()}")
    boots = d[d.content.str.startswith("Linux version")]
    print(f"reboots (kernel 'Linux version' banner): {len(boots)} at {boots.ts.dt.strftime('%Y-%m-%d %H:%M').tolist()}")

    print_header("5b. INCIDENT: Out-of-Memory killer storm")
    oom = d[d.content.str.startswith("Out of Memory")].copy()
    oom["victim"] = oom.content.str.extract(r"\((\S+)\)")[0]
    print(f"OOM kill lines: {len(oom)} ({len(oom) / len(d):.1%} of the file); victims {oom.victim.value_counts().head(6).to_dict()}")
    od = oom.set_index("ts").resample("D").size()
    od = od[od.index <= "2005-12-10"]
    print(f"first {oom.ts.min()}, last {oom.ts.max()}")
    print("OOM kills per day:", {str(k.date()): int(v) for k, v in od[od.index >= "2005-11-14"].items()})
    gap = oom.ts.diff().dt.total_seconds()
    print(f"OOM inter-arrival seconds: median {gap.median()}, share of gaps within 295-305 s: {gap.between(295, 305).mean():.1%}")
    print("OOM kills by minute-of-hour mod 5 (cron-like alignment):", (oom.ts.dt.minute % 5).value_counts().sort_index().to_dict())
    pf = d[d.content.str.contains("page allocation failure")]
    print(f"'page allocation failure' lines: {len(pf)}, first {pf.ts.min()}")
    ct = d[d.content.str.startswith("Call Trace")]
    print(f"kernel 'Call Trace' dumps: {len(ct)}, first {ct.ts.min()}")
    vm = d[d.content.str.startswith("VM: killing")]
    print(f"'VM: killing process' lines: {len(vm)}")
    for r in oom.iloc[[0, 1]].itertuples():
        print("   " + raw_line(r))
    for r in pf.iloc[[0]].itertuples():
        print("   " + raw_line(r))
    pre = d[(d.ts >= oom.ts.min() - pd.Timedelta("7D")) & (d.ts < oom.ts.min())]
    print(f"7 days before the first OOM: {len(pre)} lines, kernel lines {(pre.component_base == 'kernel').sum()}, "
          f"keyword-bad lines {pre.is_bad.sum()} -> top {pre[pre.is_bad].template.value_counts().head(3).to_dict()}")
    after_boot = oom[oom.ts > "2005-12-06 12:22:57"]
    print(f"OOM lines after the 2005-12-06 12:22 reboot: {len(after_boot)} (last {after_boot.ts.max()})")

    print_header("5c. INCIDENT: SSH authentication-failure storms (brute force)")
    af = d[d.content.str.startswith("authentication failure") & d.component.str.startswith("sshd")].copy()
    af["rhost"] = af.content.str.extract(r"rhost=(\S*)")[0]
    af["user"] = af.content.str.extract(r"user=(\S+)")[0].fillna("<unknown user>")
    print(f"sshd auth failures: {len(af)} from {af.rhost.nunique()} remote hosts on {af.ts.dt.date.nunique()} days; "
          f"users {af.user.value_counts().head(5).to_dict()}")
    ck = d[d.content.str.startswith("check pass; user unknown")]
    print(f"'check pass; user unknown' lines: {len(ck)}")
    af["burst"] = (af.groupby("rhost").ts.diff() > pd.Timedelta("10min")).groupby(af.rhost).cumsum()
    b = af.groupby(["rhost", "burst"]).agg(n=("ts", "size"), start=("ts", "min"), end=("ts", "max"),
                                            users=("user", "nunique")).reset_index()
    b["dur_min"] = (b.end - b.start).dt.total_seconds() / 60
    b["rate_per_min"] = b.n / b.dur_min.clip(lower=1)
    print(f"bursts (same remote host, gaps <10 min): {len(b)}; bursts with >=20 failures: {(b.n >= 20).sum()}, "
          f"covering {b[b.n >= 20].n.sum()} of {len(af)} failures")
    print(b.sort_values("n", ascending=False).head(8)[["rhost", "n", "start", "dur_min", "rate_per_min"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    big = b.sort_values("n", ascending=False).iloc[0]
    for r in af[(af.rhost == big.rhost) & (af.ts >= big.start)].head(3).itertuples():
        print("   " + raw_line(r))
    acc = d[d.content.str.contains("session opened for user") & d.component.str.startswith("sshd")]
    print(f"sshd 'session opened' (successful logins): {len(acc)}")
    print(f"weekly sshd failures: median {af.set_index('ts').resample('W').size().median()}, "
          f"max {af.set_index('ts').resample('W').size().max()}")

    print_header("5d. ftpd connection floods")
    c = d[(d.component_base == "ftpd") & d.content.str.startswith("connection from")].copy()
    c["ip"] = c.content.str.extract(r"from (\S+)")[0]
    print(f"ftp connections: {len(c)} from {c.ip.nunique()} IPs; top {c.ip.value_counts().head(5).to_dict()}")
    g = c.groupby(["ip", c.ts.dt.floor("min")]).size().sort_values(ascending=False)
    print("max connections from one IP in one minute:", g.head(5).to_dict())
    for r in c[c.ip == g.index[0][0]].head(2).itertuples():
        print("   " + raw_line(r))
    sshhosts = set(af.rhost)
    ftp_names = set(c.content.str.extract(r"\((\S+)\)")[0].dropna()) | set(c.ip)
    print(f"remote hosts seen in BOTH ssh failures and ftp connections: {len(sshhosts & ftp_names)}")

    print_header("6. PRECURSORS / NORMAL vs ABNORMAL")
    # weekly logrotate/syslog restart is a predictable, harmless spike; OOM storm is not
    hourly = d.set_index("ts").resample("h").size()
    print(f"hourly lines: median {hourly.median()}, p99 {hourly.quantile(.99):.0f}, max {hourly.max()} at {hourly.idxmax()}")
    sun4 = hourly[(hourly.index.dayofweek == 6) & (hourly.index.hour == 4)]
    print(f"Sunday 04:00 hour (weekly rotation) median lines {sun4.median()} vs all-hours median {hourly.median()}")
    ood = od[od.index >= "2005-11-14"]
    print("OOM daily counts show a 6-day ramp before the 2005-11-21 peak:",
          ood.loc["2005-11-15":"2005-11-21"].tolist())

    print_header("8. METRIC-LIKE SIGNALS")
    mem = d[d.content.str.contains(r"^Memory: \d+k/\d+k available|MB HIGHMEM|MB LOWMEM", regex=True)]
    print(f"boot-time memory lines: {len(mem)}; e.g. {mem.content.drop_duplicates().head(3).tolist()}")
    bog = d[d.content.str.contains("BogoMIPS")].content.drop_duplicates().head(2).tolist()
    print("CPU speed banner:", bog)
    smart = d[d.component_base == "smartd"].template.value_counts().head(4).to_dict()
    print("smartd (disk health) templates:", smart)
    to = d[d.content.str.contains(r"timed out after \d+ seconds", regex=True)]
    timeout_pattern = r"after (\d+) seconds"
    print(f"'timed out after N seconds' lines: {len(to)}; values {to.content.str.extract(timeout_pattern)[0].value_counts().to_dict()}")
    print("order of page allocation failures:", pf.content.str.extract(r"order:(\d+)")[0].value_counts().to_dict())

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    ax = axes[0]
    other = d[~d.content.str.startswith("Out of Memory")].set_index("ts").resample("D").size()
    ax.bar(od.index, od.values, width=1, color="#c0392b", label="OOM-killer lines")
    ax.plot(other.index, other.values, lw=0.8, color="#4a5a75", label="all other lines")
    for t in boots.ts:
        ax.axvline(t, color="black", lw=0.6, ls=":")
    ax.set_ylabel("lines per day")
    ax.set_yscale("symlog")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Linux syslog (single server, 2005-06 .. 2006-02): daily volume; dotted = reboot; red = Out-of-Memory kills")
    ax = axes[1]
    afd = af.set_index("ts").resample("D").size()
    ax.bar(afd.index, afd.values, width=1, color="#7d3c98", label="sshd authentication failures")
    fd = c.set_index("ts").resample("D").size()
    ax.plot(fd.index, fd.values, lw=0.8, color="#117a65", label="ftpd connections")
    ax.set_yscale("symlog")
    ax.set_ylabel("events per day")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Security noise: brute-force SSH storms and FTP connection floods (external, bursty)")
    ax.set_xlabel("date (year inferred)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "linux_timeline.png"), dpi=110)
    plt.close(fig)
    print("\nfigure written")


if __name__ == "__main__":
    main()
