"""The ONLY place that reads labels. Import this from evaluation or training-target code only.

Labels are never joined into the contract tables. Use them to score detectors, build training targets
(with the "known by cut-off" rule on Day 2), or report per-type recall.
"""
from __future__ import annotations

import pandas as pd

from .. import config as cfgmod


def load_labels(source: str = "hdfs_v1", cfg=None) -> pd.DataFrame:
    """block_id-indexed frame: label (0/1), type (nullable, evaluation only), reveal_ts (nullable)."""
    cfg = cfg or cfgmod.load()
    df = pd.read_parquet(cfg.labels_path(source))
    return df.set_index("block_id")


def known_by(labels: pd.DataFrame, cutoff_ts: int) -> pd.Series:
    """Training target under the 'known by cut-off' rule: anomalous only if revealed before cutoff_ts."""
    return ((labels["label"] == 1) & (labels["reveal_ts"] < cutoff_ts)).astype("int8")
