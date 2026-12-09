"""Synthetic log datasets for the acceptance tests (small, deterministic, nothing from the real datasets).

session mode: a job scheduler log; every line names its job (job_<n>); labels in a CSV file per job.
window mode:  a fleet-of-hosts log; labels are a field on each line ("-" = normal, "ALERT" = labelled).
"""

from __future__ import annotations

import calendar
import json
import random
import time
from pathlib import Path

T0 = calendar.timegm(time.strptime("2024-03-01 00:00:00", "%Y-%m-%d %H:%M:%S"))
DAY = 86400


def _fmt(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts))


def make_session(root: Path, name="synth_session", jobs_per_day=900, days=3, seed=7):
    rnd = random.Random(seed)
    lines, labels = [], []
    jid = 0
    for d in range(days):
        for _ in range(jobs_per_day):
            jid += 1
            j = f"job_{jid}"
            t = T0 + d * DAY + rnd.randrange(0, DAY - 2000)
            host = f"10.0.{rnd.randrange(1, 9)}.{rnd.randrange(1, 250)}"
            kind = rnd.random()
            ev = [
                (t, "INFO", "sched.Main", f"open {j} from host {host}"),
                (t, "INFO", "sched.Alloc", f"allocate 3 slots for {j}"),
            ]
            for s in range(3):
                ev.append((t + 1 + rnd.randrange(0, 2), "INFO", "worker.Slot", f"slot {s} ready for {j}"))
            bad = False
            if kind < 0.03:  # abandoned right after allocation
                ev = ev[:2]
                bad = True
            elif kind < 0.06:  # write failure, then silence
                ev.append((t + 3, "INFO", "worker.Write", f"error writing {j}: connection reset by peer"))
                bad = True
            else:
                for _s in range(3):
                    ev.append(
                        (
                            t + 5 + rnd.randrange(0, 15),
                            "INFO",
                            "worker.Write",
                            f"write finished for {j} size {rnd.randrange(1000, 9000)}",
                        )
                    )
                ev.append((t + 25 + rnd.randrange(0, 15), "INFO", "sched.Commit", f"commit {j}"))
                for _ in range(rnd.choice([0, 0, 1, 2, 5, 9])):  # reads swing with workload
                    ev.append(
                        (
                            t + 40 + rnd.randrange(0, 200),
                            "WARN" if rnd.random() < 0.3 else "INFO",
                            "worker.Read",
                            f"read {j} by client {rnd.randrange(1, 99)}",
                        )
                    )
                tc = t + 300 + rnd.randrange(0, 600)
                if kind < 0.08:  # cleanup error, revealed late
                    ev.append((tc, "WARN", "worker.Clean", f"cleanup failed for {j}: not found"))
                    bad = True
                else:
                    ev.append((tc, "INFO", "worker.Clean", f"cleanup {j}"))
            lines.extend(ev)
            labels.append((j, "bad" if bad else "ok"))
    lines.sort(key=lambda x: x[0])
    raw = root / "raw" / name / "app.log"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(f"{_fmt(ts)} {lv} {c}: {b}\n" for ts, lv, c, b in lines))
    lab = raw.parent / "labels.csv"
    lab.write_text("job,status\n" + "".join(f"{j},{s}\n" for j, s in labels))
    prof = {
        "dataset": name,
        "default_raw_path": str(raw),
        "line_format": {
            "regex": r"^(?P<date>\S+) (?P<time>\S+) (?P<severity>[A-Z]+) (?P<component>\S+): (?P<body>.*)$",
            "timestamp": {"fields": ["date", "time"], "format": "%Y-%m-%d %H:%M:%S"},
        },
        "grouping": {"mode": "session", "entity_type": "job", "key": {"source": "body", "regex": r"job_\d+"}},
        "label_source": {
            "type": "file",
            "path": str(lab),
            "key_column": "job",
            "label_column": "status",
            "positive_values": ["bad"],
        },
        "split": {"train_end": _fmt(T0 + DAY), "valid_end": _fmt(T0 + 2 * DAY)},
        "horizons_s": [2, 30],
        "min_positives": 10,
        "n_chunks": 4,
        "n_workers": 2,
    }
    pp = root / "profiles" / f"{name}.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps(prof, indent=1))
    return raw, pp


def make_window(root: Path, name="synth_window", hosts=12, days=3, seed=11):
    rnd = random.Random(seed)
    normal_msgs = [
        "heartbeat ok load {n}",
        "disk check passed in {n} ms",
        "user session opened for uid {n}",
        "cache refreshed with {n} entries",
        "scheduler tick {n}",
    ]
    lines = []
    for h in range(hosts):
        host = f"node{h:02d}"
        t = T0
        incident_until = 0
        while t < T0 + days * DAY:
            for _ in range(rnd.randrange(0, 4)):
                lines.append(
                    (
                        "-",
                        t + rnd.randrange(0, 60),
                        host,
                        "INFO",
                        "sys",
                        rnd.choice(normal_msgs).format(n=rnd.randrange(1, 999)),
                    )
                )
            if t >= incident_until and rnd.random() < 0.004:  # an incident: 10 min of warnings, then alerts
                for _k in range(rnd.randrange(3, 8)):
                    lines.append(
                        (
                            "-",
                            t + rnd.randrange(0, 600),
                            host,
                            "WARNING",
                            "mem",
                            f"correctable memory error count {rnd.randrange(1, 50)}",
                        )
                    )
                ta = t + 600 + rnd.randrange(300, 900)
                for k in range(rnd.randrange(2, 6)):
                    lines.append(
                        (
                            "ALERT",
                            ta + k * 5,
                            host,
                            "FATAL",
                            "mem",
                            f"fatal memory fault on module {rnd.randrange(0, 8)}",
                        )
                    )
                incident_until = ta + 1800
            t += 60
    lines.sort(key=lambda x: (x[1], x[2]))
    raw = root / "raw" / name / "fleet.log"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(f"{lab} {ts} {host} {sev} {comp} {body}\n" for lab, ts, host, sev, comp, body in lines))
    prof = {
        "dataset": name,
        "default_raw_path": str(raw),
        "line_format": {
            "regex": r"^(?P<label>\S+) (?P<epoch>\d+) (?P<host>\S+) (?P<severity>\S+) (?P<component>\S+) (?P<body>.*)$",
            "timestamp": {"fields": ["epoch"], "format": "epoch"},
        },
        "grouping": {
            "mode": "window",
            "entity_type": "host-window",
            "key": {"source": "field", "field": "host"},
            "window_s": 600,
        },
        "label_source": {"type": "line_field", "field": "label", "negative_values": ["-"]},
        "split": {"train_end": _fmt(T0 + DAY), "valid_end": _fmt(T0 + 2 * DAY)},
        "horizons_s": [1800],
        "lead_margin_s": 60,
        "min_positives": 10,
        "n_chunks": 4,
        "n_workers": 2,
    }
    pp = root / "profiles" / f"{name}.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps(prof, indent=1))
    return raw, pp
