"""Parse raw loghub logs (HPC, Zookeeper, Linux, Mac) into structured parquet.

Usage (run from eda/infra_os/):
  python3 -P scripts/parse_logs.py hpc       <raw HPC.log>        <out.parquet>
  python3 -P scripts/parse_logs.py zookeeper <raw Zookeeper.log>  <out.parquet>
  python3 -P scripts/parse_logs.py linux     <raw Linux.log>      <out.parquet>
  python3 -P scripts/parse_logs.py mac       <raw Mac.log>        <out.parquet>

Every output has: line_no (1-based position in the raw file), ts (datetime),
content (free-text message), template (regex-masked approximation of the
message skeleton), is_bad (error/fail/timeout... keyword present), plus the
dataset-specific header fields.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from common import bad_flag, mask  # noqa: E402

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            yield i, line.rstrip("\n").rstrip("\r")


# ---------------------------------------------------------------------------
# HPC:  <LogId> <Node> <Component> <State> <Time(epoch s)> <Flag> <Content>
# ---------------------------------------------------------------------------
HPC_RX = re.compile(r"^(\d+) (.*?) ([\d.]+) (-?\d+) ?(.*)$")


def parse_hpc(path):
    rows, bad = [], 0
    for i, line in read_lines(path):
        m = HPC_RX.match(line)
        if not m:
            bad += 1
            continue
        logid, mid, t, flag, content = m.groups()
        toks = mid.split(" ")
        quirk = ""
        if len(toks) == 3:
            node, comp, state = toks
        elif len(toks) == 4:  # e.g. "resourcemgmtdaeomon node-25 server subsys"
            comp, node, state = toks[0], toks[1], " ".join(toks[2:])
            quirk = "4tok"
        else:  # empty node field (double space)
            node, comp, state = "", toks[-2] if len(toks) > 1 else "", toks[-1]
            quirk = "empty_node"
        try:
            tv = float(t)
        except ValueError:
            tv = float("nan")
        if not (tv > 1e9):  # corrupted time like "15.560"
            quirk = (quirk + ";bad_time").strip(";")
            tv = float("nan")
        rows.append((i, int(logid), node, comp, state, tv, int(flag), content, quirk))
    df = pd.DataFrame(rows, columns=["line_no", "log_id", "node", "component", "state",
                                     "epoch", "flag", "content", "quirk"])
    df["ts"] = pd.to_datetime(df["epoch"], unit="s")
    print(f"HPC: parsed {len(df)} lines, unparseable {bad}, quirks: "
          f"{df['quirk'].value_counts().to_dict()}")
    extra = [(re.compile(r"\\042"), '"')]
    df["template"] = df["content"].map(lambda s: mask(s, extra))
    return df


# ---------------------------------------------------------------------------
# Zookeeper:  2015-07-29 17:41:41,536 - INFO  [thread:Class@line] - message
# ---------------------------------------------------------------------------
ZK_RX = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - (\w+)\s+\[(.*):([\w$.]+)@(\d+)\] - ?(.*)$")


def parse_zookeeper(path):
    rows, bad = [], []
    for i, line in read_lines(path):
        m = ZK_RX.match(line)
        if not m:
            bad.append((i, line))
            continue
        ts, lvl, thread, cls, srcline, msg = m.groups()
        rows.append((i, ts, lvl, thread, cls, int(srcline), msg))
    df = pd.DataFrame(rows, columns=["line_no", "ts", "level", "thread", "component",
                                     "src_line", "content"])
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S,%f")
    # The file is 3 server logs concatenated (each restarts at 2015-07-29).
    # A backwards time jump of more than 1 hour marks the start of the next server's log.
    seg = (df["ts"].diff().dt.total_seconds() < -3600).cumsum()
    myid = df["thread"].str.extract(r"myid=(\d+)")[0]
    seg_myid = myid.groupby(seg).agg(lambda x: x.dropna().mode().iloc[0] if x.notna().any() else None)
    df["server_myid"] = seg.map(seg_myid).astype("Int64")
    print("Zookeeper: file segments (server myid -> first line, n lines):",
          {int(seg_myid[k]): (int(df.line_no[seg == k].min()), int((seg == k).sum())) for k in seg_myid.index})
    # thread names embed peer ids / client IPs; keep a coarse thread type too
    df["thread_type"] = (df["thread"].str.replace(r"/?\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", regex=True)
                         .str.replace(r"\d+", "<N>", regex=True))
    print(f"Zookeeper: parsed {len(df)} lines, unparseable {len(bad)} {bad[:3]}")
    df["template"] = df["content"].map(mask)
    return df


# ---------------------------------------------------------------------------
# Linux syslog:  Jun  9 06:06:20 combo sshd(pam_unix)[6736]: message
# No year in the timestamp. Embedded full dates (e.g. ftpd "... at Fri Aug 12
# 12:53:21 2005") show the file starts in June 2005 and rolls into 2006.
# ---------------------------------------------------------------------------
SYSLOG_RX = re.compile(r"^(\w{3})\s+(\d+) (\d\d:\d\d:\d\d) (\S+) (.*)$")
LINUX_PROC_RX = re.compile(r"^([^:\[]+?)(?:\[(\d+)\])?: ?(.*)$")


def roll_years(months, start_year):
    """Assign a year to month numbers that wrap around (Dec -> Jan)."""
    years, y, prev = [], start_year, None
    for m in months:
        if prev is not None and m < prev:
            y += 1
        years.append(y)
        prev = m
    return years


def parse_linux(path, start_year=2005):
    rows, bad = [], []
    for i, line in read_lines(path):
        m = SYSLOG_RX.match(line)
        if not m:
            bad.append((i, line))
            continue
        mon, day, tm, host, rest = m.groups()
        p = LINUX_PROC_RX.match(rest)
        if p:
            proc, pid, msg = p.groups()
        else:
            proc, pid, msg = "", None, rest
        rows.append((i, mon, int(day), tm, host, proc.strip(), pid, msg))
    df = pd.DataFrame(rows, columns=["line_no", "month", "day", "time", "host",
                                     "component", "pid", "content"])
    mnum = df["month"].map(MONTHS)
    df["year"] = roll_years(mnum.tolist(), start_year)
    df["ts"] = pd.to_datetime(df["year"].astype(str) + "-" + mnum.astype(str) + "-"
                              + df["day"].astype(str) + " " + df["time"], format="%Y-%m-%d %H:%M:%S")
    df["pid"] = pd.to_numeric(df["pid"], errors="coerce").astype("Int64")
    # strip version suffixes like "syslogd 1.4.1" -> "syslogd" for grouping
    df["component_base"] = df["component"].str.replace(r"\s+[\d.]+$", "", regex=True)
    extra = [(re.compile(r"rhost=\S+"), "rhost=<HOST>"),
             (re.compile(r"(connection from <?\S+?>?) \([^)]*\)"), r"\1 (<HOST>)"),
             (re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \w{3} +\d+ [\d:]{8} \d{4}"), "<DATE>"),
             (re.compile(r"(user[= ])\S+"), r"\1<USER>")]
    print(f"Linux: parsed {len(df)} lines, unparseable {len(bad)} {bad[:3]}")
    df["template"] = df["content"].map(lambda s: mask(s, extra))
    return df


# ---------------------------------------------------------------------------
# Mac system.log:
#   Jul  1 09:01:05 host com.apple.CDScheduler[43]: message
#   Jul  1 09:00:56 --- last message repeated 1 time ---
#   <TAB>continuation of the previous multi-line message
# Year 2017 confirmed by embedded ISO dates (2017-07-01 .. 2017-07-08).
# ---------------------------------------------------------------------------
MAC_HDR_RX = re.compile(r"^(\w{3})\s+(\d+) (\d\d:\d\d:\d\d) (.*)$")
MAC_REPEAT_RX = re.compile(r"^--- last message repeated (\d+) times? ---\s*$")
MAC_PROC_RX = re.compile(r"^(\S+) (.+?)(?:\[(\d+)\])?(?: \(([^()]*)\))?: ?(.*)$")


def parse_mac(path, year=2017):
    recs, n_cont, bad = [], 0, []
    for i, line in read_lines(path):
        m = MAC_HDR_RX.match(line)
        if not m:
            # continuation line of a multi-line message -> append to previous
            if recs:
                recs[-1]["content"] += "\n" + line
                recs[-1]["n_cont_lines"] += 1
            n_cont += 1
            continue
        mon, day, tm, rest = m.groups()
        r = {"line_no": i, "month": mon, "day": int(day), "time": tm, "host": "",
             "component": "", "pid": None, "address": None, "content": "",
             "repeat_count": 0, "n_cont_lines": 0}
        rp = MAC_REPEAT_RX.match(rest)
        if rp:
            r["component"] = "<repeat>"
            r["repeat_count"] = int(rp.group(1))
            r["content"] = rest
            r["host"] = recs[-1]["host"] if recs else ""
        else:
            p = MAC_PROC_RX.match(rest)
            if p:
                r["host"], r["component"], pid, r["address"], r["content"] = p.groups()
                r["pid"] = int(pid) if pid else None
            else:
                bad.append((i, line))
                parts = rest.split(" ", 1)
                r["host"] = parts[0]
                r["content"] = parts[1] if len(parts) > 1 else ""
        recs.append(r)
    df = pd.DataFrame(recs)
    df["ts"] = pd.to_datetime(f"{year}-" + df["month"].map(MONTHS).astype(str) + "-"
                              + df["day"].astype(str) + " " + df["time"], format="%Y-%m-%d %H:%M:%S")
    df["pid"] = pd.to_numeric(df["pid"], errors="coerce").astype("Int64")
    # first line only for templating (continuations are mostly dumps)
    first = df["content"].str.split("\n", n=1).str[0]
    df["template"] = first.map(mask)
    print(f"Mac: {len(df)} records from raw lines; continuation lines merged: {n_cont}; "
          f"'last message repeated' records: {(df.component == '<repeat>').sum()}; "
          f"header lines without process field: {len(bad)} {bad[:3]}")
    return df


def main():
    kind, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    fn = {"hpc": parse_hpc, "zookeeper": parse_zookeeper, "linux": parse_linux,
          "mac": parse_mac}[kind]
    df = fn(src)
    df["is_bad"] = bad_flag(df["content"].str.split("\n", n=1).str[0])
    df = df.sort_values(["ts", "line_no"], kind="stable").reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {df.shape}, ts range {df.ts.min()} .. {df.ts.max()}, "
          f"approx templates {df.template.nunique()}")


if __name__ == "__main__":
    main()
