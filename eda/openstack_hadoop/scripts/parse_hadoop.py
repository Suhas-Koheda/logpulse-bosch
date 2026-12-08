"""Parse raw Hadoop (MapReduce on YARN) container logs from loghub into one parquet file.

Usage (run from eda/openstack_hadoop/):
    python3 -P scripts/parse_hadoop.py <raw_hadoop_dir> <out_parquet>

Layout: <raw>/application_<clusterTs>_<appNo>/container_<clusterTs>_<appNo>_<amAttempt>_<seq>.log
A log *event* starts with
  2015-10-17 21:24:07,348 INFO [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: <message>
and may be followed by continuation lines (Java stack traces, '\tat ...'), which we attach
to the event (n_cont_lines, exc_first_line) instead of treating them as separate events.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

raw_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])

HEAD_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2},\d{3}) (?P<level>[A-Z]+) "
    r"\[(?P<thread>[^\]]*)\] (?P<component>[A-Za-z0-9_.$]+): (?P<content>.*)$")
LOOSE_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2},\d{3}) (?P<level>[A-Z]+) (?P<content>.*)$")
CONT_RE = re.compile(r"^container_(\d+)_(\d+)_(\d+)_(\d+)\.log$")


def parse_labels(path: Path):
    lab, app_type, ftype = {}, None, None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("### "):
            app_type = s[4:].strip()
        elif s.endswith(":") and not s.startswith("+"):
            ftype = {"Normal:": "Normal", "Machine down:": "MachineDown",
                     "Network disconnection:": "NetworkDisconnection", "Disk full:": "DiskFull"}.get(s)
        elif s.startswith("+ application_") and ftype:
            lab[s[2:].strip()] = (app_type, ftype)
    return lab


labels = parse_labels(raw_dir / "abnormal_label.txt")
print("labeled applications:", len(labels))

events = []
n_phys = 0
for app_dir in sorted(raw_dir.glob("application_*")):
    app = app_dir.name
    for f in sorted(app_dir.glob("container_*.log")):
        m = CONT_RE.match(f.name)
        am_attempt, seq = int(m.group(3)), int(m.group(4))
        cur = None
        with open(f, encoding="utf-8", errors="replace") as fh:
            for ln, line in enumerate(fh, 1):
                n_phys += 1
                line = line.rstrip("\n").rstrip("\r")
                hm = HEAD_RE.match(line)
                loose = None if hm else LOOSE_RE.match(line)
                if hm or loose:
                    d = (hm or loose).groupdict()
                    d.update(app_id=app, container_id=f.name[:-4], am_attempt=am_attempt, container_seq=seq,
                             line_no=ln, parse_ok=bool(hm), n_cont_lines=0, exc_first_line=None)
                    d.setdefault("thread", None)
                    d.setdefault("component", None)
                    events.append(d)
                    cur = d
                else:
                    if cur is None:
                        continue
                    cur["n_cont_lines"] += 1
                    if cur["exc_first_line"] is None and line.strip() and not line.startswith("\tat "):
                        cur["exc_first_line"] = line.strip()[:300]

df = pd.DataFrame(events)
print("physical lines:", n_phys, " events:", len(df), " continuation lines attached:", int(df.n_cont_lines.sum()),
      " loose-parsed events:", int((~df.parse_ok).sum()))

df["ts"] = pd.to_datetime(df.date + " " + df.time, format="%Y-%m-%d %H:%M:%S,%f")
df["is_am"] = df.container_seq.eq(1)
df["app_type"] = df.app_id.map(lambda a: labels.get(a, (None, None))[0])
df["failure_type"] = df.app_id.map(lambda a: labels.get(a, (None, None))[1])
df["is_abnormal_app"] = df.failure_type.ne("Normal")
df["component_short"] = df.component.str.split(".").str[-1]

c = df.content.fillna("")
full = c + " " + df.exc_first_line.fillna("")
df["attempt_id"] = c.str.extract(r"(attempt_\d+_\d+_[mr]_\d+_\d+)")[0]
df["task_type"] = df.attempt_id.str.extract(r"_([mr])_")[0]
# hosts mentioned anywhere in the message (+first exception line)
HOST_RE = r"(?i)\b(minint-[a-z0-9]+|msra-sa-\d+|04dn8iq)\b"
df["host_mentioned"] = full.str.extract(HOST_RE)[0].str.upper()
# numeric signals
df["progress"] = pd.to_numeric(c.str.extract(r"Progress of TaskAttempt \S+ is : ([\d.]+)")[0])
hr = c.str.extract(r"headroom=<memory:(-?\d+), vCores:(-?\d+)>")
df["headroom_mem_mb"] = pd.to_numeric(hr[0])
df["headroom_vcores"] = pd.to_numeric(hr[1])
df["lease_fail_s"] = pd.to_numeric(c.str.extract(r"Failed to renew lease for \[[^\]]*\] for (\d+) seconds")[0])
df["retry_n"] = pd.to_numeric(c.str.extract(r"Already tried (\d+) time\(s\)")[0])
df["bytes"] = pd.to_numeric(c.str.extract(r"(?:Read (\d+) bytes from map-output|total size: (\d+) bytes)").bfill(axis=1)[0])
df["completed_tasks"] = pd.to_numeric(c.str.extract(r"Num completed Tasks: (\d+)")[0])
sched = c.str.extract(r"PendingReds:(\d+) ScheduledMaps:(\d+) ScheduledReds:(\d+) AssignedMaps:(\d+) AssignedReds:(\d+) "
                      r"CompletedMaps:(\d+) CompletedReds:(\d+)")
for i, n in enumerate(["pending_reds", "scheduled_maps", "scheduled_reds", "assigned_maps", "assigned_reds",
                       "completed_maps", "completed_reds"]):
    df[n] = pd.to_numeric(sched[i])
df["job_transition_to"] = c.str.extract(r"Job Transitioned from \w+ to (\w+)")[0]

# container -> host map from AM lines "... using containerId: [container_X on NM: [HOST.domain:port]"
cm = c.str.extract(r"using containerId: \[(container_\S+) on NM: \[([^.\]:]+)")
cmap = pd.Series(cm[1].values, index=cm[0].values).dropna()
cmap = cmap[~cmap.index.duplicated()].str.upper()
df["container_host"] = df.container_id.map(cmap)
print("containers with known host:", df.drop_duplicates("container_id").container_host.notna().sum(),
      "of", df.container_id.nunique())


def mask(s: str) -> str:
    s = re.sub(r"(appattempt|attempt|task|container|job|jvm|application)_[0-9_a-z]+", r"\1_<ID>", s)
    s = re.sub(r"BP-[\d.-]+:blk_\d+_\d+", "<BLK>", s)
    s = re.sub(r"blk_\d+(_\d+)?", "<BLK>", s)
    s = re.sub(r"DFSClient_NONMAPREDUCE_-?\d+_\d+", "DFSClient_<ID>", s)
    s = re.sub(r"(?i)\b(minint-[a-z0-9]+|msra-sa-\d+|04dn8iq)(\.fareast\.corp\.microsoft\.com)?\b", "<HOST>", s)
    s = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", "<IP>", s)
    s = re.sub(r"hdfs://\S+", "<HDFS_PATH>", s)
    s = re.sub(r"(/[\w.\-]+){2,}/?", "<PATH>", s)
    s = re.sub(r"-?\b\d+(\.\d+)?\b", "<N>", s)
    return s


uniq = pd.Series(df.content.fillna("").unique())
tmap = dict(zip(uniq, uniq.map(mask)))
df["template"] = df.content.fillna("").map(tmap)
tids = {t: f"H{i:03d}" for i, t in enumerate(df.template.value_counts().index, 1)}
df["template_id"] = df.template.map(tids)
df["exc_class"] = full.str.extract(r"\b((?:java|org)\.[\w.$]+(?:Exception|Error))\b")[0]

keep = ["app_id", "app_type", "failure_type", "is_abnormal_app", "container_id", "am_attempt", "container_seq",
        "is_am", "container_host", "line_no", "parse_ok", "ts", "level", "thread", "component", "component_short",
        "content", "template_id", "template", "n_cont_lines", "exc_first_line", "exc_class", "attempt_id",
        "task_type", "host_mentioned", "progress", "headroom_mem_mb", "headroom_vcores", "lease_fail_s", "retry_n",
        "bytes", "completed_tasks", "pending_reds", "scheduled_maps", "scheduled_reds", "assigned_maps",
        "assigned_reds", "completed_maps", "completed_reds", "job_transition_to"]
df = df[keep]
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out_path, index=False)
print("distinct templates:", df.template.nunique())
print("wrote", out_path, df.shape)
