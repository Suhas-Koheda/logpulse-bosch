"""Draft profiles for several unseen formats with the LLM, validate them deterministically, and tabulate.
  LLM_MAX_RETRIES=12 .venv/bin/python reports/profile_drafts/run_all.py
Expects reports/profile_drafts/prep_hadoop.py to have been run (default output /tmp/claude-1000/lp_drafts)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from logpulse.core import llm  # noqa: E402
from logpulse.core.profile_draft import draft_profile  # noqa: E402

PREP = Path("/tmp/claude-1000/lp_drafts")
SOURCES = [
    ("zookeeper_draft", "data/raw/Zookeeper/Zookeeper.log", None, "Zookeeper (Java log4j)"),
    ("openssh_draft", "data/raw/OpenSSH/SSH.log", None, "OpenSSH (syslog, no year)"),
    ("linux_draft", "data/raw/Linux/Linux.log", None, "Linux (syslog, no year)"),
    ("hadoop_draft", str(PREP / "hadoop_all.log"), str(PREP / "hadoop_labels.csv"), "Hadoop (YARN containers, concatenated)"),
    ("apache_draft", "data/raw/Apache/Apache.log", None, "Apache error log"),
    ("hdfs_control_draft", "data/raw/HDFS_v1/HDFS.log", None, "HDFS (control: hand-written profile exists)"),
]
only = set(sys.argv[1:])
rows = []
u0 = llm.usage_summary()
for name, raw, lab, fmt in SOURCES:
    if only and name not in only:
        continue
    t0 = time.time()
    try:
        r = draft_profile(raw, name, label_file=lab)
        v, p = r["validation"], r["profile"]
        rows.append({"format": fmt, "dataset": name, "parse_rate": v["parse_rate"], "ts_rate": v["ts_rate"],
                     "ts_plausible_rate": v["ts_plausible_rate"], "ordering": v.get("ordering_nondecreasing_rate"),
                     "key_coverage": v["key_coverage"], "templates": v.get("drain_templates"),
                     "unique_keys": v.get("unique_masked_keys"), "revisions": v["revisions"],
                     "grouping": f"{p['grouping']['mode']}:{p['grouping']['key'].get('field') or p['grouping']['key'].get('regex')}",
                     "label_source": p["label_source"].get("type"), "needs_default_year": p["draft_meta"]["needs_ingest_default_year"],
                     "onboardable": p["draft_meta"]["onboardable_with_current_ingest"], "seconds": round(time.time() - t0)})
    except Exception as e:
        rows.append({"format": fmt, "dataset": name, "error": f"{type(e).__name__}: {str(e)[:200]}", "seconds": round(time.time() - t0)})
    print(json.dumps(rows[-1]), flush=True)
u1 = llm.usage_summary()
usage = {k: u1[k] - u0.get(k, 0) for k in ["calls", "cache_hits", "prompt_tokens", "completion_tokens", "errors"]}
out = Path("reports/profile_drafts/summary.json")
prev = json.loads(out.read_text()) if out.exists() and only else {"rows": []}
keep = [r for r in prev.get("rows", []) if r["dataset"] not in {x["dataset"] for x in rows}]
out.write_text(json.dumps({"rows": keep + rows, "llm_usage_this_run": usage}, indent=1))
print("usage this run:", usage)
