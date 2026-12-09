"""Fingerprint of a dataset: raw path, file size, modified time, parser version, feature version, and the profile's content hash.
Same fingerprint -> reuse the bundle. Changed fingerprint -> onboarding must run again."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .features import FEATURE_VERSION
from .ingest import PARSER_VERSION
from .profile import content_hash


def fingerprint(raw_path, prof) -> tuple[str, dict]:
    p = Path(raw_path).resolve()
    st = os.stat(p)
    parts = {
        "path": str(p),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "parser_version": PARSER_VERSION,
        "feature_version": FEATURE_VERSION,
        "profile_hash": content_hash(prof),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16], parts
