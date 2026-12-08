"""EDA for OpenSSH (SSH.log): brute-force waves, sessions, precursors, correlation.

usage: python3 -P scripts/eda_openssh.py <processed_dir> <figures_dir>
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import PALETTE, GRAY, INK2, STATUS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 140)


def hdr(t):
    print("\n" + "=" * 8 + " " + t)


def main():
    proc, figdir = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(os.path.join(proc, "OpenSSH.parquet"))
    df = df.sort_values("line_no").reset_index(drop=True)

    hdr("scale & span")
    print("lines", len(df), "first", df.ts.iloc[0], "last", df.ts.iloc[-1], "span", df.ts.max() - df.ts.min())
    back = (df.ts.diff() < pd.Timedelta(0)).sum()
    print("timestamps going backwards (out-of-order lines):", back)
    print(df.loc[df.ts.diff() < pd.Timedelta(0), ["line_no", "ts", "content"]].head(5).to_string())
    print("hosts", df.host.unique(), "process", df.process.unique())
    per_day = df.set_index("ts").resample("D").size()
    print("per-day lines:\n", per_day.to_string())
    gaps = df.ts.sort_values().diff()
    big = gaps[gaps > pd.Timedelta(hours=6)]
    print("gaps > 6h:")
    for idx, g in big.items():
        print("   gap", g, "ending at", df.ts.sort_values().loc[idx])
    hourly = df.set_index("ts").resample("h").size()
    print("hourly lines: median", hourly.median(), "p95", hourly.quantile(.95), "max", hourly.max(), "at", hourly.idxmax())
    print("zero-line hours:", (hourly == 0).sum(), "of", len(hourly))
    hod = df.groupby(df.ts.dt.hour).size()
    print("hour-of-day profile (lines):", hod.to_dict())

    hdr("pid = one TCP connection handled by a forked sshd child")
    print("distinct pids", df.pid.nunique())
    # Linux pids wrap around (pid_max ~32768) -> the same pid is reused for different
    # connections over 28 days. Session = same pid with no gap > 30 min.
    d2 = df.sort_values(["pid", "ts", "line_no"])
    new_sess = (d2.pid != d2.pid.shift()) | (d2.ts.diff() > pd.Timedelta(minutes=30))
    df.loc[d2.index, "session_id"] = new_sess.cumsum().values
    df["session_id"] = df["session_id"].astype(int)
    print("sessions (pid + no 30-min gap):", df.session_id.nunique(),
          "-> avg reuse per pid %.2f" % (df.session_id.nunique() / df.pid.nunique()))
    sess = df.groupby("session_id").agg(start=("ts", "min"), end=("ts", "max"), n=("ts", "size"))
    sess["dur_s"] = (sess.end - sess.start).dt.total_seconds()
    print("lines per session: median", sess.n.median(), "p90", sess.n.quantile(.9), "max", sess.n.max())
    print("session duration s: median", sess.dur_s.median(), "p90", sess.dur_s.quantile(.9), "p99", sess.dur_s.quantile(.99),
          "max", sess.dur_s.max())
    legit = df[df.event == "session_opened"].session_id
    ld = sess.loc[sess.index.isin(legit), "dur_s"]
    print("legit (accepted) sessions: n", len(ld), "median dur s", ld.median(), "max", ld.max())

    hdr("event categories")
    ev = df.event.value_counts()
    print((pd.DataFrame({"n": ev, "pct": (100 * ev / len(df)).round(2)})).to_string())
    # attempts = failed password lines + "message repeated N times" multiplier
    fail_mask = df.event.isin(["failed_password", "failed_password_invalid_user", "failed_none"])
    rep_mask = df.event == "message_repeated"
    df["attempts"] = 0
    df.loc[fail_mask, "attempts"] = 1
    df.loc[rep_mask, "attempts"] = df.loc[rep_mask, "repeat_count"]
    print("failed password attempts (incl. 'message repeated' multiplier):", int(df.attempts.sum()),
          "| failed lines", int(fail_mask.sum()), "| repeated-lines", int(rep_mask.sum()),
          "carrying", int(df.loc[rep_mask, "repeat_count"].sum()), "extra attempts")

    hdr("templates")
    print("generic regex-masked templates:", df.template.nunique())
    t2 = df.template.str.replace(r"(invalid user|Invalid user|for|user=|user) (?!<IP>)\S+", r"\1 <USER>", regex=True)
    t2 = t2.str.replace(r"getaddrinfo for \S+ \[", "getaddrinfo for <HOST> [", regex=True)
    t2 = t2.str.replace(r"rhost=\S+", "rhost=<HOST>", regex=True)
    t2 = t2.str.replace(r"maps to \S+,", "maps to <HOST>,", regex=True)
    print("templates after also masking user/host names:", t2.nunique())
    vc = t2.value_counts()
    cum = vc.cumsum() / vc.sum()
    print("top-5 cover %.1f%%, top-10 %.1f%%, top-20 %.1f%%" % (100 * cum.iloc[4], 100 * cum.iloc[9], 100 * cum.iloc[min(19, len(cum) - 1)]))
    print("templates seen once:", (vc == 1).sum())
    print(vc.head(25).to_string())
    print("rare templates (<=5 occurrences):")
    print(vc[vc <= 5].to_string())

    hdr("source IPs & attackers")
    ips = df.dropna(subset=["src_ip"])
    print("distinct source IPs", ips.src_ip.nunique())
    att = df.groupby("src_ip").agg(attempts=("attempts", "sum"), lines=("ts", "size"), first=("ts", "min"),
                                   last=("ts", "max"), pids=("pid", "nunique"))
    acc_ip = df.loc[df.event == "accepted_password", "src_ip"]
    att["accepted"] = att.index.isin(acc_ip)
    att = att.sort_values("attempts", ascending=False)
    tot = att.attempts.sum()
    att["share"] = (100 * att.attempts / tot).round(2)
    att["active_h"] = ((att["last"] - att["first"]).dt.total_seconds() / 3600).round(1)
    att["rate_per_min"] = (att.attempts / ((att["last"] - att["first"]).dt.total_seconds() / 60).clip(lower=1)).round(2)
    print(att.head(15).to_string())
    print("IPs with >=1 failed attempt:", (att.attempts > 0).sum(), "| IPs with >=100:", (att.attempts >= 100).sum(),
          "| >=1000:", (att.attempts >= 1000).sum())
    print("top-10 IPs share of attempts: %.1f%%" % att.share.head(10).sum())
    # users targeted
    users = df.loc[df.event.isin(["failed_password", "failed_password_invalid_user", "invalid_user"]), "user"]
    print("distinct usernames tried", users.nunique())
    print(users.value_counts().head(15).to_string())

    hdr("legitimate logins")
    acc = df[df.event == "accepted_password"]
    print("accepted logins", len(acc), "users", acc.user.value_counts().to_dict())
    print("accepted from IPs:", acc.src_ip.value_counts().head(10).to_dict())
    print("IPs that both failed AND succeeded:")
    both = att[(att.accepted) & (att.attempts > 0)]
    print(both.to_string())
    for ip in both.index[:5]:
        sub = df[(df.src_ip == ip) & (df.event.isin(["failed_password", "failed_password_invalid_user", "accepted_password"]))]
        print("  ", ip, sub.event.value_counts().to_dict(), "users", sub.user.value_counts().to_dict())
    acc_hod = acc.groupby(acc.ts.dt.hour).size()
    print("accepted logins by hour of day:", acc_hod.to_dict())

    hdr("hourly attack intensity, anomaly flagging (robust z on hourly attempts)")
    h = df.set_index("ts").attempts.resample("h").sum()
    med, mad = h.median(), (h - h.median()).abs().median()
    z = (h - med) / (1.4826 * mad + 1e-9)
    print("hourly attempts: median", med, "MAD", mad, "p95", h.quantile(.95), "max", h.max(), "at", h.idxmax())
    print("hours with robust z > 5:", (z > 5).sum(), "of", len(h))
    top_hours = h.sort_values(ascending=False).head(10)
    for t, v in top_hours.items():
        sub = df[(df.ts >= t) & (df.ts < t + pd.Timedelta(hours=1))]
        top = sub.groupby("src_ip").attempts.sum().sort_values(ascending=False)
        print(f"   {t}  attempts={int(v)}  top IP {top.index[0]} ({int(top.iloc[0])}, {100*top.iloc[0]/v:.0f}%)  distinct IPs={sub.src_ip.nunique()}")

    # waves: contiguous activity per top IP (gap > 30 min splits a wave)
    hdr("attack waves of top IPs (gap>30min splits)")
    waves = []
    for ip in att.index[:10]:
        s = df[(df.src_ip == ip) & (df.attempts > 0)].ts.sort_values()
        wid = (s.diff() > pd.Timedelta(minutes=30)).cumsum()
        for _, g in s.groupby(wid.values):
            if len(g) >= 50:
                a = df.loc[g.index, "attempts"].sum()
                waves.append((ip, g.min(), g.max(), int(a), round((g.max() - g.min()).total_seconds() / 60, 1)))
    wv = pd.DataFrame(waves, columns=["ip", "start", "end", "attempts", "minutes"]).sort_values("attempts", ascending=False)
    wv["per_min"] = (wv.attempts / wv.minutes.clip(lower=1)).round(1)
    print(wv.head(20).to_string())

    hdr("precursors: what happens before an IP's first password attempt / ramp-up shape")
    first_fail = df[df.attempts > 0].groupby("src_ip").ts.min()
    first_any = df.dropna(subset=["src_ip"]).groupby("src_ip").ts.min()
    lead = (first_fail - first_any.reindex(first_fail.index)).dt.total_seconds()
    print("lead time (first line from IP -> first failed password), top-50 attacker IPs:")
    l50 = lead.reindex(att.index[:50])
    print("   median s", l50.median(), "share with >60s lead:", round((l50 > 60).mean(), 2))
    # first-hour attempt rate vs peak hourly rate for the top waves
    for _, w in wv.head(6).iterrows():
        s = df[(df.src_ip == w.ip) & (df.ts >= w.start) & (df.ts <= w.end)].set_index("ts").attempts.resample("10min").sum()
        print(f"   {w.ip} wave {w.start:%m-%d %H:%M}: attempts per 10-min, first 6 bins {s.head(6).astype(int).tolist()} peak {int(s.max())}")
    # global pre-wave: 6 hours before the top-3 hours
    for t in top_hours.index[:3]:
        pre = h[t - pd.Timedelta(hours=6): t]
        print(f"   6h before {t}: {pre.astype(int).tolist()}")

    hdr("session (pid) sequences - most common event chains")
    chains = df.sort_values("line_no").groupby("session_id").event.apply(lambda s: " > ".join(pd.unique(s)))
    print(chains.value_counts().head(12).to_string())

    hdr("correlation: shared username dictionaries across IPs")
    inv = df[df.event == "invalid_user"].groupby("src_ip").user.apply(set)
    inv = inv[inv.map(len) >= 20]
    print("IPs that tried >=20 distinct invalid usernames:", len(inv))
    keys = list(inv.index)
    sims = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = inv[keys[i]], inv[keys[j]]
            sims.append((keys[i], keys[j], len(a & b) / len(a | b), len(a), len(b)))
    sims = pd.DataFrame(sims, columns=["ip1", "ip2", "jaccard", "n1", "n2"]).sort_values("jaccard", ascending=False)
    print(sims.head(10).to_string())
    print("pairs with Jaccard>0.5:", (sims.jaccard > 0.5).sum(), "of", len(sims))
    # /24 subnets
    sub24 = att[att.attempts > 0].index.to_series().str.rsplit(".", n=1).str[0]
    s24 = att[att.attempts > 0].groupby(sub24.values).attempts.agg(["sum", "size"]).sort_values("sum", ascending=False)
    print("top /24 subnets by attempts (sum, #IPs):")
    print(s24.head(8).to_string())

    hdr("sshd restarts / server events")
    print(df[df.content.str.contains("Server listening|Received signal|fatal: no hostkey|error: connect_to", regex=True)][["ts", "pid", "content"]].to_string())

    hdr("example raw lines")
    for e in ["reverse_mapping_break_in", "invalid_user", "failed_password", "message_repeated", "too_many_auth_failures",
              "accepted_password", "pam_ignoring_max_retries"]:
        r = df[df.event == e].iloc[0]
        print(f"[{e}] {r.ts}  sshd[{r.pid}]: {r.content}")

    # ------------------------------------------------------------ figure
    common.set_style()
    top_ips = list(att.index[:5])
    hh = df[df.attempts > 0].copy()
    hh["who"] = np.where(hh.src_ip.isin(top_ips), hh.src_ip, "all other IPs")
    piv = hh.pivot_table(index=pd.Grouper(key="ts", freq="h"), columns="who", values="attempts", aggfunc="sum").fillna(0)
    piv = piv.reindex(pd.date_range(df.ts.min().floor("h"), df.ts.max().ceil("h"), freq="h"), fill_value=0)
    order = top_ips + ["all other IPs"]
    piv = piv[order]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    bottom = np.zeros(len(piv))
    colors = PALETTE[:5] + [GRAY]
    for c, col in zip(order, colors):
        lbl = f"{c}  ({int(att.loc[c, 'attempts']):,} attempts)" if c in att.index else f"{c} ({int(piv[c].sum()):,})"
        ax1.bar(piv.index, piv[c].values, bottom=bottom, width=1 / 24, color=col, label=lbl, linewidth=0, align="edge")
        bottom += piv[c].values
    ax1.set_ylabel("failed password attempts / hour")
    ax1.set_title("Brute-force waves: hourly failed SSH password attempts, top-5 source IPs stacked", fontsize=10)
    ax1.legend(loc="upper left", ncol=2)
    acc_d = acc.set_index("ts").resample("h").size().reindex(piv.index, fill_value=0)
    ax2.bar(acc_d.index, acc_d.values, width=1 / 24, color=STATUS["good"], align="edge", linewidth=0)
    ax2.set_ylabel("accepted\nlogins / hour")
    ax2.set_title(f"Legitimate traffic: {len(acc)} accepted password logins over 28 days", fontsize=10)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    gap_start = pd.Timestamp("2017-12-23 12:00")
    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp("2017-12-24"), pd.Timestamp("2017-12-29"), color="#f3f3f3", zorder=0)
    ax1.text(pd.Timestamp("2017-12-26 12:00"), ax1.get_ylim()[1] * 0.9, "logging gap\n(Dec 24-28)", ha="center",
             fontsize=8, color=INK2)
    common.suptitle(fig, "OpenSSH (LabSZ server): attack traffic dwarfs legitimate use",
                    "Year not in log - assumed Dec 2017/Jan 2018. 'message repeated N times' lines counted as N attempts.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(figdir, "01_openssh_bruteforce_waves.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
