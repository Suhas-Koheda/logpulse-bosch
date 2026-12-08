"""Prepare the Hadoop (loghub) source for profile drafting: the raw data is ~980 per-container files whose lines
do not carry the application id. We concatenate them into ONE file, prefixing every line with
"<application_id> <container_id> " (a common log-shipping convention), and turn abnormal_label.txt (a markdown list)
into a CSV label file keyed by application id. Nothing is downloaded.

  .venv/bin/python reports/profile_drafts/prep_hadoop.py [out_dir]   (default /tmp/claude-1000/lp_drafts)
"""
import csv
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "data" / "raw" / "Hadoop"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-1000/lp_drafts")
out.mkdir(parents=True, exist_ok=True)
n = 0
with open(out / "hadoop_all.log", "w", encoding="utf-8", errors="replace") as w:
    for app in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("application_")):
        for f in sorted(app.glob("*.log")):
            with open(f, encoding="utf-8", errors="replace") as r:
                for line in r:
                    line = line.rstrip("\n")
                    if line:
                        w.write(f"{app.name} {f.stem} {line}\n")
                        n += 1
rows, section = [], None
for line in (root / "abnormal_label.txt").read_text().splitlines():
    s = line.strip()
    if s.endswith(":") and not s.startswith("+"):
        section = s[:-1].strip()
    m = re.match(r"\+\s*(application_\d+_\d+)", s)
    if m and section:
        rows.append({"application_id": m.group(1), "label": 0 if section.lower() == "normal" else 1, "failure": section})
with open(out / "hadoop_labels.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["application_id", "label", "failure"])
    wr.writeheader()
    wr.writerows(rows)
print(f"{n:,} lines -> {out / 'hadoop_all.log'}; {len(rows)} labelled applications "
      f"({sum(r['label'] for r in rows)} abnormal) -> {out / 'hadoop_labels.csv'}")
