"""Dataset profile: everything source-specific lives here (a JSON file), never in core code.

Required keys
  dataset            short name used for folders
  line_format        {"regex": named groups, "timestamp": {"fields": [...], "format": strptime | "epoch"},
                      "severity_field", "component_field", "body_field"}
  grouping           {"mode": "session" | "window", "entity_type": str,
                      "key": {"source": "body", "regex": str} | {"source": "field", "field": str},
                      "window_s": int (window mode)}
  label_source       {"type": "file", "path", "key_column", "label_column", "positive_values": [...]}  (entity level)
                   | {"type": "line_field", "field", "negative_values": [...]}                           (line level)
  split              {"train_end": "YYYY-MM-DD HH:MM:SS", "valid_end": ...}  (naive log time, treated as UTC)
  horizons_s         list of prediction horizons in seconds
Optional
  masks              extra [{"name", "regex"}] applied before the generic masks when mining templates
  lead_margin_s      default 300 (window mode: labelled lines this close after the window are part of the failure)
  exclude_labelled_lines   default false (line-level labels: drop labelled lines from events, e.g. "non-alert lines only")
  validation_periods default 3
  risk_thresholds    default {"high": 0.5, "medium": 0.1}
  min_positives      default 50
  max_vocab          default 300; first_occurrence_top_k default 60
"""

from __future__ import annotations

import calendar
import hashlib
import json
from datetime import datetime
from pathlib import Path

DEFAULTS = {
    "lead_margin_s": 300,
    "exclude_labelled_lines": False,
    "validation_periods": 3,
    "risk_thresholds": {"high": 0.5, "medium": 0.1},
    "min_positives": 50,
    "masks": [],
    "max_vocab": 300,
    "first_occurrence_top_k": 60,
    "drain_sim_th": 0.9,
    "n_chunks": 48,
    "n_workers": 12,
    "drift_thresholds": {"unseen_share": 0.05, "js_divergence": 0.2},
}
REQUIRED = ["dataset", "line_format", "grouping", "label_source", "split", "horizons_s"]


class ProfileError(ValueError):
    pass


def to_epoch(s: str) -> int:
    return calendar.timegm(datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timetuple())


def load(path) -> dict:
    p = json.loads(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ProfileError(f"profile {path} misses keys: {missing}")
    prof = {**DEFAULTS, **p}
    mode = prof["grouping"].get("mode")
    if mode not in ("session", "window"):
        raise ProfileError("grouping.mode must be 'session' or 'window'")
    if mode == "window" and not prof["grouping"].get("window_s"):
        raise ProfileError("window mode needs grouping.window_s")
    if prof["label_source"].get("type") not in ("file", "line_field"):
        raise ProfileError("label_source.type must be 'file' or 'line_field'")
    prof["split_epoch"] = {
        "train_end": to_epoch(prof["split"]["train_end"]),
        "valid_end": to_epoch(prof["split"]["valid_end"]),
    }
    prof["_path"] = str(Path(path).resolve())
    return prof


def content_hash(prof: dict) -> str:
    keep = {k: v for k, v in prof.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def split_of(ts: int, prof: dict) -> str:
    s = prof["split_epoch"]
    return "train" if ts < s["train_end"] else ("validation" if ts < s["valid_end"] else "test")
