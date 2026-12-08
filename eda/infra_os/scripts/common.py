"""Shared helpers for the infra/OS log EDA (HPC, Zookeeper, Linux, Mac).

Scripts are run with `python3 -P`, so each script adds this folder to sys.path
explicitly before `import common`.
"""
import re

import pandas as pd

# ---------------------------------------------------------------------------
# Template approximation by masking variable parts.
# A "template" is the constant skeleton of a log message; the variable parts
# (numbers, IPs, ids, paths...) are replaced by placeholders so that messages
# produced by the same print statement collapse to the same string.
# Order matters: more specific patterns first.
# ---------------------------------------------------------------------------
_MASKS = [
    (re.compile(r"(?i)\b(?:https?|ftp|file)://\S+"), "<URL>"),
    (re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<UUID>"),
    (re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\w.])"), "<IP>"),
    (re.compile(r"(?i)\b(?:[0-9a-f]{1,2}:){5}[0-9a-f]{1,2}\b"), "<MAC>"),
    (re.compile(r"(?i)\b0x[0-9a-f]+\b"), "<HEX>"),
    # long hex-ish tokens without 0x (hashes, ids) that contain at least one digit
    (re.compile(r"(?i)\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8,}\b"), "<HEX>"),
    # file-system paths with 2+ components
    (re.compile(r"(?<![\w>])(?:~?/[\w.\-@+%:]+){2,}/?"), "<PATH>"),
    # any digit run (optionally with . , : separators) -> <NUM>
    (re.compile(r"\d+(?:[.,:]\d+)*"), "<NUM>"),
]
_MULTI = re.compile(r"(?:<NUM>[\s,]*){2,}")


def mask(msg: str, extra=None) -> str:
    """Return an approximate template for a log message."""
    if not isinstance(msg, str):
        return ""
    s = msg
    if extra:
        for rx, rep in extra:
            s = rx.sub(rep, s)
    for rx, rep in _MASKS:
        s = rx.sub(rep, s)
    s = _MULTI.sub("<NUM> ", s)
    return re.sub(r"\s+", " ", s).strip()


def template_stats(templates: pd.Series, top=15):
    """Head/long-tail summary of template frequencies."""
    vc = templates.value_counts()
    n = vc.sum()
    cum = vc.cumsum() / n
    out = {
        "n_lines": int(n),
        "n_templates": int(len(vc)),
        "top1_share": float(vc.iloc[0] / n),
        "top10_share": float(vc.iloc[:10].sum() / n),
        "templates_for_90pct": int((cum < 0.90).sum() + 1),
        "templates_for_99pct": int((cum < 0.99).sum() + 1),
        "singletons": int((vc == 1).sum()),
        "templates_lt10": int((vc < 10).sum()),
    }
    return out, vc.head(top)


# Generic "something is wrong" keywords, used as an unsupervised severity proxy
# when the log has no level field.
BAD_RX = re.compile(
    r"(?i)\b(?:error|err\b|errors|fail|failed|failure|fatal|panic|critical|crit|"
    r"timeout|timed out|time out|exception|abort|aborted|refused|denied|unable|"
    r"cannot|can't|not responding|unavailable|halt|killed|segfault|corrupt|"
    r"invalid|unreachable|lost|broken|crash|crashed)\b"
)


def bad_flag(s: pd.Series) -> pd.Series:
    return s.fillna("").str.contains(BAD_RX)


def print_header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def robust_z(x: pd.Series) -> pd.Series:
    """Median/MAD z-score: robust to the very spikes we try to find."""
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0:
        mad = (x - med).abs().mean() or 1.0
    return (x - med) / (1.4826 * mad)
