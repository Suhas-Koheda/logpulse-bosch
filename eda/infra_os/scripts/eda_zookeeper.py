"""EDA for the ZooKeeper log (parsed parquet).

Usage (from eda/infra_os/):
  python3 -P scripts/eda_zookeeper.py data/processed/Zookeeper.parquet figures/ <raw Zookeeper.log>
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

pd.set_option("display.width", 230)
pd.set_option("display.max_colwidth", 140)
pd.set_option("display.max_rows", 300)


def show(rows, cols=("ts", "server_myid", "level", "thread", "component", "content")):
    for r in rows.itertuples():
        print("   " + " | ".join(str(getattr(r, c)) for c in cols))


def main():
    src, figdir, raw = sys.argv[1], sys.argv[2], sys.argv[3]
    d = pd.read_parquet(src)
    d["hexsid"] = d.content.str.extract(r"(?:session|sessionid:?)\s+(0x[0-9a-f]+)")[0]

    print_header("1. FORMAT")
    with open(raw, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i in (0, 30000):
                print("raw example:", line.rstrip())
            if i > 30000:
                break
    print("fields: date time,ms | level | [thread:Class@sourceLine] | message")
    print("file segments (server myid -> first line, lines):",
          d.groupby("server_myid").line_no.agg(["min", "size"]).to_dict("index"))
    raw_order = d.sort_values("line_no")
    neg = raw_order.groupby("server_myid").ts.diff().dt.total_seconds()
    print(f"within-server out-of-order lines (time goes backwards): {(neg < 0).sum()}, min step {neg.min()} s")

    print_header("2. SCALE / TIME")
    print(f"lines {len(d)}; span {d.ts.min()} .. {d.ts.max()} = {(d.ts.max() - d.ts.min()) / pd.Timedelta('1D'):.1f} days")
    day = d.set_index("ts").resample("D").size()
    print("lines per day:", {str(k.date()): int(v) for k, v in day.items()})
    print(f"days with zero lines: {(day == 0).sum()} of {len(day)}")
    hr = d.set_index("ts").resample("h").size()
    print(f"active hours (>=1 line): {(hr > 0).sum()} of {len(hr)}; busiest hour {hr.idxmax()} with {hr.max()} lines "
          f"({hr.max() / len(d):.1%} of the whole file)")
    print(f"share of lines on 2015-07-29: {day.iloc[0] / len(d):.1%}")
    ph = d.set_index("ts").groupby("server_myid").resample("h").size().unstack(0).fillna(0)
    print("hours where server 1 logs and 2,3 are silent:", int(((ph[1] > 0) & (ph[2] == 0) & (ph[3] == 0)).sum()))

    print_header("3. LEVELS / THREADS / COMPONENTS")
    print(pd.crosstab(d.server_myid, d.level, margins=True).to_string())
    print("thread types:", d.thread_type.value_counts().head(15).to_dict())
    print("component (Java class):", d.component.value_counts().head(15).to_dict())
    ips = d.content.str.extractall(r"/(10\.10\.34\.\d+)")[0]
    print(f"distinct 10.10.34.x IPs mentioned: {ips.nunique()} -> {sorted(ips.unique(), key=lambda s: int(s.split('.')[-1]))}")
    sidip = d.content.str.extract(r"Cannot open channel to (\d) at election address /(10\.10\.34\.\d+)").dropna().drop_duplicates()
    print("peer id -> IP (from 'Cannot open channel'):", sidip.values.tolist())

    print_header("4. TEMPLATES")
    stats, top = template_stats(d.template)
    print(stats)
    print(top.to_string())
    print("ERROR templates:", d[d.level == "ERROR"].template.value_counts().to_dict())
    print("WARN templates (top):", d[d.level == "WARN"].template.value_counts().head(10).to_dict())

    print_header("5a. INCIDENT: 2015-07-29 19:03-19:40 election-port connection storm")
    w = d[(d.ts >= "2015-07-29 19:00") & (d.ts < "2015-07-29 20:00")]
    m = w.set_index("ts").resample("min").size()
    print("lines per minute:", {k.strftime("%H:%M"): int(v) for k, v in m[m > 0].items()})
    cb = w[w.template.str.startswith("Connection broken")]
    peer_pattern = r"id (\d+),"
    print(f"'Connection broken' lines in the hour: {len(cb)}; peer ids named: {cb.content.str.extract(peer_pattern)[0].value_counts().to_dict()}")
    print("per-server counts of the 5-line reconnect cycle:", cb.server_myid.value_counts().to_dict())
    req = w[w.template.str.startswith("Received connection request")]
    print("connection requests by source IP:", req.content.str.extract(r"/(10\.10\.34\.\d+)")[0].value_counts().to_dict())
    print("ERROR lines in that hour by minute/server:",
          w[w.level == "ERROR"].groupby([w.ts.dt.strftime("%H:%M"), "server_myid"]).size().to_dict())
    print("first lines of the ERROR burst:")
    show(w[w.level == "ERROR"].head(3))
    print("first lines of the reconnect cycle:")
    show(cb.head(1))
    show(w[(w.ts >= cb.ts.iloc[0]) & (w.server_myid == cb.server_myid.iloc[0])].head(6))

    print_header("5b. LEADER ELECTIONS")
    el = d[d.content.str.contains(r"ELECTION TOOK - \d+", regex=True)].copy()
    el["role"] = el.content.str.extract(r"^(\w+) -")[0]
    el["ms"] = el.content.str.extract(r"TOOK - (\d+)")[0].astype(int)
    print(f"elections completed (per-server 'ELECTION TOOK' lines): {len(el)}; by role {el.role.value_counts().to_dict()}")
    print("election duration ms:", el.ms.describe().round(0).to_dict())
    lead = el[el.role == "LEADING"][["ts", "server_myid", "ms"]]
    print("leaders over time (ts, myid, ms):")
    print(lead.to_string(index=False))
    starts = d[d.content == "Starting quorum peer"]
    print("process (re)starts per server:", starts.server_myid.value_counts().sort_index().to_dict())
    # restart vs lost-leader triggered LOOKING
    look = d[d.content == "LOOKING"].copy()
    look["after_restart"] = [((starts.server_myid == r.server_myid) & (starts.ts <= r.ts) &
                              (starts.ts > r.ts - pd.Timedelta("10s"))).any() for r in look.itertuples()]
    print(f"LOOKING (election entered) events: {len(look)}; right after a process start: {look.after_restart.sum()}; "
          f"after losing the leader (no restart): {(~look.after_restart).sum()}")
    zx = d.content.str.extract(r"zxid[=: ]+(0x[0-9a-f]+)")[0].dropna()
    ep = zx.map(lambda h: int(h, 16) >> 32)
    print(f"epochs seen in zxids (each new leader = new epoch): min {ep.min()} max {ep.max()}")

    print_header("5c. INCIDENT: 2015-08-24 15:26 -> 08-25 11:26 server 1 isolated (no quorum)")
    w = d[(d.ts >= "2015-08-24 15:00") & (d.ts < "2015-08-25 11:26")]
    print("lines by server:", w.server_myid.value_counts().to_dict())
    print("server-1 templates:", w[w.server_myid == 1].template.value_counts().head(5).to_dict())
    show(w[w.server_myid == 1].iloc[[13, 14, 15, 16, 17, 18, -3, -2, -1]])
    nt = d[d.template == "Notification time out: <NUM>"].copy()
    nt["v"] = nt.content.str.extract(r"(\d+)")[0].astype(int)
    print("Notification time-out values (ms) overall:", nt.v.value_counts().sort_index().to_dict())
    print("Notification time-out by server:", nt.groupby("server_myid").v.agg(["size", "max"]).to_dict("index"))
    after = d[(d.ts >= "2015-08-24 15:26") & (d.server_myid != 1)]
    print("what ends it (first lines from servers 2,3 after server 1 restarted at 15:26):")
    show(after.head(3))
    j = d[(d.server_myid == 1) & d.content.str.startswith("FOLLOWING - LEADER ELECTION TOOK") & (d.ts >= "2015-08-25")]
    show(j.head(1))

    print_header("5d. SESSIONS")
    est = d[d.template.str.startswith("Established session")]
    exp = d[d.template.str.startswith("Expiring session")]
    print(f"sessions established: {len(est)}; expired: {len(exp)}; 'caught end of stream' WARN: "
          f"{(d.template == 'caught end of stream exception').sum()}; 'ZooKeeperServer not running' closes: "
          f"{d.template.str.contains('ZooKeeperServer not running').sum()}")
    print("expiries by server (only the leader expires sessions):", exp.server_myid.value_counts().to_dict())
    eh = exp.groupby(exp.ts.dt.floor("h")).size().sort_values(ascending=False)
    print("top expiry hours:", {str(k): int(v) for k, v in eh.head(6).items()})
    sid_top = d.hexsid.dropna().map(lambda h: int(h, 16) >> 56)
    print("session-id top byte (= id of server that created the session):", sid_top.value_counts().to_dict())
    chk = est.assign(owner=est.hexsid.map(lambda h: int(h, 16) >> 56))
    print(f"   check: Established-session lines whose id top byte == logging server: {(chk.owner == chk.server_myid).mean():.1%}")
    cli = d.content.str.extract(r"client /(10\.10\.34\.\d+)")[0].dropna()
    print(f"distinct client IPs: {cli.nunique()}")

    print_header("6. PRECURSORS")
    bad = d[d.level.isin(["WARN", "ERROR"])]
    bm = bad.set_index("ts").resample("min").size()
    base = bm.median()
    print(f"WARN+ERROR per minute: median over all minutes {base}, mean {bm.mean():.2f}")
    for t in look[~look.after_restart].drop_duplicates("ts").ts.dt.floor("min").unique()[:12]:
        prev = bad[(bad.ts >= t - pd.Timedelta("30min")) & (bad.ts < t)]
        prev10 = prev[prev.ts >= t - pd.Timedelta("10min")]
        print(f"   election (lost leader) at {t}: WARN/ERROR in previous 30 min = {len(prev)} "
              f"(last 10 min = {len(prev10)}); top {prev.template.value_counts().head(2).to_dict()}")
    t_storm = pd.Timestamp("2015-07-29 19:13")
    pre = d[(d.ts >= t_storm - pd.Timedelta("15min")) & (d.ts < t_storm)]
    print(f"15 min before the 19:13 storm: {len(pre)} lines; levels {pre.level.value_counts().to_dict()}; "
          f"templates {pre.template.value_counts().head(4).to_dict()}")

    print_header("7. CORRELATION ACROSS SERVERS")
    # for each LEADING event, which servers entered LOOKING within +-5 min
    for r in lead.itertuples():
        lk = look[(look.ts >= r.ts - pd.Timedelta("5min")) & (look.ts <= r.ts)]
        print(f"   new leader {r.server_myid} at {r.ts}: servers LOOKING in previous 5 min: "
              f"{sorted(lk.server_myid.unique().tolist())}, restarts in previous 5 min: "
              f"{sorted(starts[(starts.ts >= r.ts - pd.Timedelta('5min')) & (starts.ts <= r.ts)].server_myid.unique().tolist())}")

    print_header("8. METRIC-LIKE SIGNALS")
    print("election duration (ms): see 5b; notification back-off (ms): see 5c")
    neg = est.content.str.extract(r"negotiated timeout (\d+)")[0].astype(int)
    print("negotiated session timeout ms:", neg.value_counts().to_dict())
    print("expired-session timeout ms:", exp.content.str.extract(r"timeout of (\d+)ms")[0].value_counts().to_dict())
    snap = d[d.template.str.startswith("Snapshotting")]
    print(f"snapshots: {len(snap)}; zxid counter (low 32 bits) at snapshot max {zx.map(lambda h: int(h, 16) & 0xffffffff).max()}")
    acc = d[d.template.str.startswith("Accepted socket connection")]
    print(f"client connections accepted: {len(acc)}; per active hour median "
          f"{acc.set_index('ts').resample('h').size().replace(0, np.nan).median()}")

    # ------------------------------------------------------------------ figures
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), gridspec_kw={"height_ratios": [2, 1.2]})
    ax = axes[0]
    colors = {1: "#2471a3", 2: "#c0392b", 3: "#117a65"}
    for sid in [1, 2, 3]:
        x = ph[sid]
        x = x[x > 0]
        ax.scatter(x.index, x.values, s=10, color=colors[sid], label=f"server myid={sid}", alpha=0.8)
    for r in lead.itertuples():
        ax.axvline(r.ts, color=colors[r.server_myid], lw=0.6, ls="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("lines per hour (log)")
    ax.set_title("ZooKeeper (3-server ensemble): hourly log volume per server; dashed = new leader elected (colour = leader)")
    ax.annotate("19:13-19:37 election-port\nreconnect storm (~53k lines)", xy=(pd.Timestamp("2015-07-29 19:00"), 17000),
                xytext=(pd.Timestamp("2015-08-03"), 8000), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.annotate("server 1 alone, no quorum:\n'Cannot open channel' every 60 s",
                xy=(pd.Timestamp("2015-08-24 20:00"), 180), xytext=(pd.Timestamp("2015-08-12"), 1500),
                arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.legend(fontsize=8, loc="upper center")
    ax = axes[1]
    w = nt[(nt.ts >= "2015-08-24 15:26") & (nt.ts < "2015-08-24 16:00")]
    ax.step(w.ts, w.v / 1000, where="post", color="#2471a3")
    ax.set_ylabel("notification time-out (s)")
    ax.set_title("Exponential back-off while server 1 cannot reach peers 2 and 3 (2015-08-24): 0.4 s -> 60 s cap")
    ax.set_xlabel("time")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "zookeeper_timeline.png"), dpi=110)
    plt.close(fig)
    print("\nfigure written")


if __name__ == "__main__":
    main()
