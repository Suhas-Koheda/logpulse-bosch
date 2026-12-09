"""Where things live. Dataset names only ever arrive here as arguments (from a profile)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def canonical_dir(dataset: str) -> Path:
    return ROOT / "data" / "canonical" / dataset


def labels_dir(dataset: str) -> Path:
    return ROOT / "data" / "canonical_labels" / dataset


def bundles_root(dataset: str) -> Path:
    return ROOT / "bundles" / dataset
