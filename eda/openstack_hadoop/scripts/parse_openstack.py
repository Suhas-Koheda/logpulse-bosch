"""Parse raw OpenStack (nova) logs from loghub into one structured parquet file.

Usage (run from eda/openstack_hadoop/):
    python3 -P scripts/parse_openstack.py <raw_dir> <loghub_2k_dir> <out_parquet>

Each raw line looks like:
  <logrecord> <date> <time> <pid> <level> <component> [<request context>] <content>
e.g.
  nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO
  nova.osapi_compute.wsgi.server [req-38101a0b-... 113d3a99... 54fadb41... - - -]
  10.11.10.1 "GET /v2/<tenant>/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

raw_dir, loghub_dir, out_path = map(Path, sys.argv[1:4])

LINE_RE = re.compile(
    r"^(?P<logrecord>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d{3}) "
    r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+)(?: (?:\[(?P<ctx>[^\]]*)\] )?(?P<content>.*))?$"
)
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
INST_RE = re.compile(r"\[instance: (" + UUID + r")\]")
INST_ANY_RE = re.compile(r"(?:instance |servers/|instances/)(" + UUID + ")")
HTTP_RE = re.compile(
    r'^(?P<client_ip>\S+) "(?P<method>[A-Z]+) (?P<path>\S+) HTTP/1\.1" status: (?P<status>\d+) '
    r"len: (?P<len>\d+) time: (?P<rt>[\d.]+)"
)
TOOK_RE = re.compile(r"Took ([\d.]+) seconds to (spawn|build|destroy|deallocate)")
CLAIM_RE = re.compile(r"Attempting claim: memory (\d+) MB, disk (\d+) GB, vcpus (\d+) CPU")
FINAL_RE = re.compile(
    r"Final resource view: name=\S+ phys_ram=(\d+)MB used_ram=(\d+)MB phys_disk=(\d+)GB "
    r"used_disk=(\d+)GB total_vcpus=(\d+) used_vcpus=(\d+)"
)
SYNC_RE = re.compile(r"found (\d+) instances in the database and (\d+) instances on the hypervisor")


def mask(s: str) -> str:
    """Turn a concrete message into a template by masking variable parts."""
    s = re.sub(UUID, "<UUID>", s)
    s = re.sub(r"req-<UUID>", "<REQ>", s)
    s = re.sub(r"\b[0-9a-f]{32}\b", "<HEX32>", s)
    s = re.sub(r"\b[0-9a-f]{40}\b", "<SHA1>", s)
    s = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>", s)
    s = re.sub(r"/v2/<HEX32>/servers(?:/detail)?\S*", "/v2/<T>/servers..", s)
    s = re.sub(r"/openstack/\S*", "/openstack/..", s)
    s = re.sub(r"(/var/lib/nova/instances|/usr/lib/python2\.7)\S*", r"\1/..", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", s)
    return s


def norm_path(p: str) -> str:
    p = re.sub(r"/v2/[0-9a-f]{32}", "/v2/<tenant>", p)
    p = re.sub(UUID, "<uuid>", p)
    p = re.sub(r"\?.*$", "?<query>", p)
    return p


def loghub_template_regexes(path: Path):
    """Compile loghub's 2k-sample templates (<*> = wildcard) into regexes."""
    t = pd.read_csv(path)
    out = []
    for eid, tpl in zip(t.EventId, t.EventTemplate):
        rx = "^" + re.escape(tpl).replace(re.escape("<*>"), ".*?") + "$"
        out.append((eid, re.compile(rx)))
    return out


lh_tpls = loghub_template_regexes(loghub_dir / "OpenStack_2k.log_templates.csv")

rows = []
for split, fname in [("normal1", "openstack_normal1.log"), ("normal2", "openstack_normal2.log"),
                     ("abnormal", "openstack_abnormal.log")]:
    with open(raw_dir / fname, encoding="utf-8", errors="replace") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            m = LINE_RE.match(line)
            if not m:
                rows.append(dict(split=split, line_no=ln, parse_ok=False, content=line))
                continue
            d = m.groupdict()
            d["split"] = split
            d["line_no"] = ln
            d["parse_ok"] = True
            rows.append(d)

df = pd.DataFrame(rows)
print("parsed lines:", len(df), "unparsed:", (~df.parse_ok).sum())

df["service"] = df.logrecord.str.extract(r"^([a-z-]+)\.log")[0]
df["ts"] = pd.to_datetime(df.date + " " + df.time, format="%Y-%m-%d %H:%M:%S.%f")
df["pid"] = pd.to_numeric(df.pid)
ctx = df.ctx.fillna("")
df["req_id"] = ctx.str.extract(r"^(req-" + UUID + ")")[0]
df["user_id"] = ctx.str.extract(r"^req-\S+ ([0-9a-f]{32})")[0]
df["tenant_id"] = ctx.str.extract(r"^req-\S+ [0-9a-f]{32} ([0-9a-f]{32})")[0]
df["ctx_kind"] = np.where(df.ctx.isna(), "none",
                  np.where(ctx == "-", "dash",
                  np.where(df.user_id.notna(), "user_request", "system_request")))

c = df.content.fillna("")
inst = c.str.extract(INST_RE)[0]
inst2 = c.str.extract(INST_ANY_RE)[0]
df["instance_id"] = inst.fillna(inst2)

h = c.str.extract(HTTP_RE)
df["client_ip"] = h.client_ip
df["http_method"] = h.method
df["http_path"] = h.path.map(lambda p: norm_path(p) if isinstance(p, str) else p)
df["http_status"] = pd.to_numeric(h.status)
df["resp_len"] = pd.to_numeric(h["len"])
df["resp_time_s"] = pd.to_numeric(h.rt)

t = c.str.extract(TOOK_RE)
df["took_s"] = pd.to_numeric(t[0])
df["took_what"] = t[1]
cl = c.str.extract(CLAIM_RE)
df["claim_mem_mb"] = pd.to_numeric(cl[0])
df["claim_disk_gb"] = pd.to_numeric(cl[1])
df["claim_vcpus"] = pd.to_numeric(cl[2])
fr = c.str.extract(FINAL_RE)
df["host_used_ram_mb"] = pd.to_numeric(fr[1])
df["host_used_disk_gb"] = pd.to_numeric(fr[3])
df["host_used_vcpus"] = pd.to_numeric(fr[5])
sy = c.str.extract(SYNC_RE)
df["sync_db_instances"] = pd.to_numeric(sy[0])
df["sync_hv_instances"] = pd.to_numeric(sy[1])

# Templates: our own regex masking, plus loghub 2k-sample EventIds where they match.
df["template"] = c.map(mask)
uniq = pd.Series(df.content.dropna().unique())


def lh_match(s):
    for eid, rx in lh_tpls:
        if rx.match(s):
            return eid
    return None


lh_map = {s: lh_match(s) for s in uniq}
df["loghub_event_id"] = df.content.map(lh_map)
tmpl_ids = {t: f"T{i:03d}" for i, t in enumerate(df.template.value_counts().index, 1)}
df["template_id"] = df.template.map(tmpl_ids)

labels = [l.strip() for l in (raw_dir / "anomaly_labels.txt").read_text().splitlines()
          if re.fullmatch(UUID, l.strip())]
df["is_anomalous_instance"] = df.instance_id.isin(labels)
df["split_is_abnormal"] = df.split.eq("abnormal")

keep = ["split", "line_no", "parse_ok", "logrecord", "service", "ts", "pid", "level", "component",
        "ctx_kind", "req_id", "user_id", "tenant_id", "instance_id", "content", "template_id",
        "template", "loghub_event_id", "client_ip", "http_method", "http_path", "http_status",
        "resp_len", "resp_time_s", "took_s", "took_what", "claim_mem_mb", "claim_disk_gb",
        "claim_vcpus", "host_used_ram_mb", "host_used_disk_gb", "host_used_vcpus",
        "sync_db_instances", "sync_hv_instances", "is_anomalous_instance", "split_is_abnormal"]
df = df[keep]
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out_path, index=False)
print("labels:", labels)
print("rows flagged anomalous-instance:", int(df.is_anomalous_instance.sum()))
print("distinct masked templates:", df.template.nunique())
print("loghub 2k template coverage: %.2f%%" % (100 * df.loghub_event_id.notna().mean()))
print("wrote", out_path, df.shape)
