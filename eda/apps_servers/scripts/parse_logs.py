"""Parse the full raw logs (OpenSSH, Apache, HealthApp, Proxifier, Android_v1) into
structured parquet files.

usage: python3 -P scripts/parse_logs.py <raw_dir> <processed_dir> [Name ...]

Every output row = one raw line. Common columns:
  line_no   1-based line number in the raw file (keeps original order)
  ts        pandas Timestamp (year inferred where the log omits it - see ts_note)
  content   free-text message part
  template  regex-masked message (numbers/IPs/hex/paths replaced) = approx. event type
plus dataset-specific fields (level, component, pid, IP, user, bytes ...).
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import mask_template  # noqa: E402

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def read_lines(path):
    # split on "\n" only: str.splitlines() would also split on \x85, \x1c, \u2028 ...
    # which occur inside some Android messages and would create fake lines.
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        lines = fh.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def add_templates(df, col="content"):
    # cache: many messages repeat verbatim
    uniq = pd.unique(df[col].astype(object))
    mp = {u: mask_template(u) for u in uniq}
    df["template"] = df[col].map(mp)
    return df


# ------------------------------------------------------------------ OpenSSH
SSH_RX = re.compile(r"^(\w{3})\s+(\d{1,2}) (\d\d:\d\d:\d\d) (\S+) (\S+?)\[(\d+)\]: (.*)$")
SSH_PATTERNS = [  # (category, regex) - first match wins
    ("message_repeated", re.compile(r"^message repeated (\d+) times: \[ Failed password for (?:invalid user )?(.*?) from (\S+) port (\d+)")),
    ("failed_password_invalid_user", re.compile(r"^Failed password for invalid user (.*?) from (\S+) port (\d+)")),
    ("failed_password", re.compile(r"^Failed password for (.*?) from (\S+) port (\d+)")),
    ("failed_none", re.compile(r"^Failed none for invalid user (.*?) from (\S+) port (\d+)")),
    ("accepted_password", re.compile(r"^Accepted password for (.*?) from (\S+) port (\d+)")),
    ("accepted_other", re.compile(r"^Accepted \S+ for (.*?) from (\S+) port (\d+)")),
    ("invalid_user", re.compile(r"^Invalid user (.*?) from (\S+)$")),
    ("invalid_user_preauth", re.compile(r"^input_userauth_request: invalid user (.*?) \[preauth\]")),
    ("pam_auth_failure", re.compile(r"^pam_unix\(sshd:auth\): authentication failure;.*rhost=(\S*)(?:\s+user=(\S+))?")),
    ("pam_check_pass_unknown", re.compile(r"^pam_unix\(sshd:auth\): check pass; user unknown")),
    ("pam_more_failures", re.compile(r"^PAM (\d+) more authentication failures?;.*rhost=(\S*)")),
    ("pam_ignoring_max_retries", re.compile(r"^PAM service\(sshd\) ignoring max retries")),
    ("reverse_mapping_break_in", re.compile(r"^reverse mapping checking getaddrinfo for (\S+) \[(\S+)\] failed - POSSIBLE BREAK-IN ATTEMPT")),
    ("addr_not_map_break_in", re.compile(r"^Address (\S+) maps to (\S+), but this does not map back to the address - POSSIBLE BREAK-IN ATTEMPT")),
    ("too_many_auth_failures", re.compile(r"^Disconnecting: Too many authentication failures for (.*?) \[preauth\]")),
    ("received_disconnect", re.compile(r"^(?:error: )?Received disconnect from (\S+?):? ")),
    ("connection_closed", re.compile(r"^Connection closed by (\S+)")),
    ("no_identification", re.compile(r"^Did not receive identification string from (\S+)")),
    ("bad_protocol", re.compile(r"^Bad protocol version identification .* from (\S+)")),
    ("session_opened", re.compile(r"^pam_unix\(sshd:session\): session opened for user (\S+)")),
    ("session_closed", re.compile(r"^pam_unix\(sshd:session\): session closed for user (\S+)")),
    ("connection_reset", re.compile(r"^fatal: (?:Write|Read) failed|Connection reset by peer")),
]
IP_RX = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])")
USER_GROUP = {"failed_password_invalid_user": 0, "failed_password": 0, "failed_none": 0,
              "accepted_password": 0, "accepted_other": 0, "invalid_user": 0,
              "invalid_user_preauth": 0, "too_many_auth_failures": 0, "session_opened": 0,
              "session_closed": 0, "message_repeated": 1}


def ssh_classify(msg):
    for cat, rx in SSH_PATTERNS:
        m = rx.search(msg)
        if m:
            user = None
            if cat in USER_GROUP:
                user = m.group(USER_GROUP[cat] + 1)
            elif cat == "pam_auth_failure":
                user = m.group(2)
            rep = int(m.group(1)) if cat == "message_repeated" else 1
            return cat, user, rep
    return "other", None, 1


def parse_openssh(raw_dir):
    path = os.path.join(raw_dir, "OpenSSH", "SSH.log")
    rows, bad = [], 0
    for i, line in enumerate(read_lines(path), 1):
        m = SSH_RX.match(line)
        if not m:
            bad += 1
            continue
        mon, day, t, host, proc, pid, msg = m.groups()
        rows.append((i, mon, int(day), t, host, proc, int(pid), msg))
    df = pd.DataFrame(rows, columns=["line_no", "month", "day", "time", "host", "process", "pid", "content"])
    # Year is not in the line. Log spans Dec -> Jan; file packaged Jan 2018, so assume
    # Dec = 2017, Jan = 2018 (inferred, weekday unreliable).
    year = np.where(df["month"] == "Dec", 2017, 2018)
    mon = df["month"].map(MONTHS)
    df["ts"] = pd.to_datetime(pd.DataFrame({"year": year, "month": mon, "day": df["day"]}).astype(int)
                              ) + pd.to_timedelta(df["time"])
    cls = df["content"].map(ssh_classify)
    df["event"] = [c[0] for c in cls]
    df["user"] = [c[1] for c in cls]
    df["repeat_count"] = [c[2] for c in cls]
    df["src_ip"] = df["content"].str.extract(IP_RX, expand=False)
    df["src_port"] = pd.to_numeric(df["content"].str.extract(r" port (\d+)", expand=False), errors="coerce")
    df = add_templates(df)
    df["ts_note"] = "year inferred (Dec=2017, Jan=2018)"
    df = df.drop(columns=["month", "day", "time"])
    return df, bad


# ------------------------------------------------------------------ Apache
AP_RX = re.compile(r"^\[(\w{3}) (\w{3}) (\d\d) (\d\d:\d\d:\d\d) (\d{4})\] \[(\w+)\] (.*)$")
AP_PATTERNS = [
    ("jk2_found_child", re.compile(r"^jk2_init\(\) Found child (\d+) in scoreboard slot (\d+)")),
    ("jk2_cant_find_child", re.compile(r"^jk2_init\(\) Can't find child (\d+) in scoreboard")),
    ("workerenv_init_ok", re.compile(r"^workerEnv\.init\(\) ok")),
    ("mod_jk_error_state", re.compile(r"^mod_jk child workerEnv in error state (\d+)")),
    ("mod_jk_child_init", re.compile(r"^mod_jk child init (-?\d+) (-?\d+)")),
    ("dir_index_forbidden", re.compile(r"^\[client \S+\] Directory index forbidden")),
    ("file_not_exist", re.compile(r"^\[client \S+\] File does not exist")),
    ("client_other", re.compile(r"^\[client \S+\]")),
    ("script_not_found", re.compile(r"^script not found or unable to stat")),
]


def parse_apache(raw_dir):
    path = os.path.join(raw_dir, "Apache", "Apache.log")
    rows, last_ts = [], None
    for i, line in enumerate(read_lines(path), 1):
        m = AP_RX.match(line)
        if m:
            _, mon, d, t, y, lvl, msg = m.groups()
            last_ts = f"{y}-{MONTHS[mon]:02d}-{d} {t}"
            rows.append((i, last_ts, lvl, msg, False))
        else:
            # orphan continuation line (no timestamp/level): inherit previous timestamp
            rows.append((i, last_ts, None, line.strip(), True))
    df = pd.DataFrame(rows, columns=["line_no", "ts", "level", "content", "orphan_line"])
    df["ts"] = pd.to_datetime(df["ts"])
    ev = []
    sub = []
    for msg in df["content"]:
        for cat, rx in AP_PATTERNS:
            mm = rx.search(msg)
            if mm:
                ev.append(cat)
                sub.append(mm.group(1) if cat in ("mod_jk_error_state", "jk2_found_child", "jk2_cant_find_child") else None)
                break
        else:
            ev.append("other")
            sub.append(None)
    df["event"] = ev
    df["event_arg"] = sub  # error state number / child pid
    df["client_ip"] = df["content"].str.extract(r"^\[client (\S+)\]", expand=False)
    df = add_templates(df)
    df["ts_note"] = np.where(df["orphan_line"], "orphan line: ts forward-filled", "")
    return df, int(df["orphan_line"].sum())


# ------------------------------------------------------------------ HealthApp
HA_RX = re.compile(r"^(\d{4})(\d{1,4})-(\d{1,2}):(\d{1,2}):(\d{1,2}):(\d{1,3})\|([^|]*)\|(\d+)\|(.*)$")


def parse_healthapp(raw_dir):
    path = os.path.join(raw_dir, "HealthApp", "HealthApp.log")
    rows, bad, ambiguous, nul_lines = [], 0, 0, []
    for i, line in enumerate(read_lines(path), 1):
        if line.startswith("\x00"):
            # NUL-byte padding = file was not flushed before an unclean shutdown/reboot
            nul_lines.append(i)
            line = line.lstrip("\x00")
        m = HA_RX.match(line)
        if not m:
            bad += 1
            continue
        y, md, hh, mi, ss, ms, comp, pid, msg = m.groups()
        # date is NOT zero padded: 20171223 = 2017-12-23 but 201813 = 2018-1-3
        if len(md) == 4:
            mo, dd = int(md[:2]), int(md[2:])
        elif len(md) == 2:
            mo, dd = int(md[0]), int(md[1])
        else:  # 3 digits ambiguous (e.g. 2018112). Not present in this file.
            ambiguous += 1
            mo, dd = (int(md[:2]), int(md[2])) if int(md[:2]) <= 12 else (int(md[0]), int(md[1:]))
        ts = pd.Timestamp(int(y), mo, dd, int(hh), int(mi), int(ss), int(ms) * 1000)
        rows.append((i, ts, comp, int(pid), msg))
    df = pd.DataFrame(rows, columns=["line_no", "ts", "component", "pid", "content"])
    df["module"] = df["component"].str.split("_").str[0]  # Step / HiH
    df["nul_prefix"] = df["line_no"].isin(nul_lines)
    df = add_templates(df)
    df["ts_note"] = "date/time fields not zero-padded; parsed explicitly"
    return df, (bad, ambiguous, len(nul_lines))


# ------------------------------------------------------------------ Proxifier
PX_RX = re.compile(r"^\[(\d\d)\.(\d\d) (\d\d:\d\d:\d\d)\] (.*)$")
PX_PROG = re.compile(r"^(\S+(?: \*64)?) - (.*)$")
PX_TARGET = re.compile(r"^(\S+?):(\d+) (.*)$")
PX_CLOSE = re.compile(r"^close, (\d+) bytes(?: \([\d.]+ [KMG]B\))? sent, (\d+) bytes(?: \([\d.]+ [KMG]B\))? received, lifetime (.*)$")
PX_OPEN = re.compile(r"^open through proxy (\S+?):(\d+) (\w+)")
PX_ERR = re.compile(r"^error : (.*)$")


def lifetime_seconds(s):
    s = s.strip()
    if s.startswith("<"):
        return 0.5  # "<1 sec"
    parts = [int(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def px_error_kind(e):
    if "canceled before the completion" in e:
        return "request_canceled"
    if "cannot establish a connection with the target" in e:
        return "proxy_cannot_reach_target"
    if "Could not resolve" in e:
        return "cannot_resolve_proxy"
    if "connection attempt failed" in e:
        return "proxy_connect_failed"
    if "closed the connection unexpectedly" in e:
        return "proxy_closed_unexpectedly"
    return "other_error"


def parse_proxifier(raw_dir):
    path = os.path.join(raw_dir, "Proxifier", "Proxifier.log")
    rows, bad = [], 0
    for i, line in enumerate(read_lines(path), 1):
        m = PX_RX.match(line)
        if not m:
            bad += 1
            continue
        mo, dd, t, rest = m.groups()
        prog = host = event = err_kind = proxy = None
        port = sent = recv = life = status = None
        mp = PX_PROG.match(rest)
        if mp:
            prog, body = mp.groups()
            mt = PX_TARGET.match(body)
            if mt:
                host, port, act = mt.groups()
                port = int(port)
                if (mc := PX_CLOSE.match(act)):
                    event = "close"
                    sent, recv, life = int(mc.group(1)), int(mc.group(2)), lifetime_seconds(mc.group(3))
                elif (mo2 := PX_OPEN.match(act)):
                    event = "open"
                    proxy = mo2.group(1)
                elif (me := PX_ERR.match(act)):
                    event = "error"
                    err_kind = px_error_kind(me.group(1))
                    sc = re.search(r"(?:status code|error) (\d+)", me.group(1))
                    status = int(sc.group(1)) if sc else None
                else:
                    event = "other"
            else:
                event = "other"
            content = body
        else:
            event = "system"
            content = rest
        rows.append((i, mo, dd, t, prog, host, port, event, err_kind, status, sent, recv, life, proxy, content))
    df = pd.DataFrame(rows, columns=["line_no", "mon", "day", "time", "program", "target_host", "target_port", "event",
                                     "error_kind", "error_code", "bytes_sent", "bytes_received", "lifetime_s", "proxy",
                                     "content"])
    # No year in the log. File has two separate captures: 10.30 (one day) and 07.26-07.27.
    # File packaged Jul 2017 -> assume 07.xx = 2017 and 10.30 = 2016 (inferred).
    yr = np.where(df["mon"] == "10", 2016, 2017)
    df["ts"] = pd.to_datetime(pd.Series(yr).astype(str) + "-" + df["mon"] + "-" + df["day"] + " " + df["time"])
    df["session"] = np.where(df["mon"] == "10", "A_10-30", "B_07-26/27")
    df = df.drop(columns=["mon", "day", "time"])
    for c in ["target_port", "error_code", "bytes_sent", "bytes_received"]:
        df[c] = df[c].astype("Int64")
    df["lifetime_s"] = df["lifetime_s"].astype("float64")
    df = add_templates(df)
    df["ts_note"] = "year inferred (10.30=2016, 07.xx=2017); two separate capture sessions"
    return df, bad


# ------------------------------------------------------------------ Android
AN_RX = re.compile(r"^(\d\d)-(\d\d) (\d\d:\d\d:\d\d\.\d{3})\s+(\d+)\s+(\d+) ([VDIWEF]) (.*?)\s*: ?(.*)$")
# a few lines have a tag without the ": " separator -> take first token as tag
AN_RX2 = re.compile(r"^(\d\d)-(\d\d) (\d\d:\d\d:\d\d\.\d{3})\s+(\d+)\s+(\d+) ([VDIWEF]) (\S+?)(?=[<\[ ]|$) ?(.*)$")


def parse_android(raw_dir):
    path = os.path.join(raw_dir, "Android_v1", "Android.log")
    rows, bad = [], 0
    for i, line in enumerate(read_lines(path), 1):
        m = AN_RX.match(line) or AN_RX2.match(line)
        if not m:
            bad += 1
            continue
        mo, dd, t, pid, tid, lvl, tag, msg = m.groups()
        rows.append((i, f"2016-{mo}-{dd} {t}", int(pid), int(tid), lvl, tag.strip(), msg))
    df = pd.DataFrame(rows, columns=["line_no", "ts", "pid", "tid", "level", "tag", "content"])
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S.%f")
    df = add_templates(df)
    df["ts_note"] = "year 2016 taken from embedded app timestamps"
    return df, bad


PARSERS = {
    "OpenSSH": parse_openssh,
    "Apache": parse_apache,
    "HealthApp": parse_healthapp,
    "Proxifier": parse_proxifier,
    "Android_v1": parse_android,
}


def main():
    raw_dir, out_dir = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(PARSERS)
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        t0 = time.time()
        df, info = PARSERS[name](raw_dir)
        out = os.path.join(out_dir, f"{name}.parquet")
        df.to_parquet(out, index=False)
        print(f"{name}: rows={len(df):,} unparsed/orphan={info} templates~{df['template'].nunique():,} "
              f"-> {out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
