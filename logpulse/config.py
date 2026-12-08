"""Single source of configuration. Every module calls load() and never hard-codes split cut-offs."""
from __future__ import annotations

import calendar
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "logpulse.toml"


def to_epoch(s: str) -> int:
    """Naive log time string -> epoch seconds (log time is treated as UTC)."""
    return calendar.timegm(datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timetuple())


@dataclass(frozen=True)
class Config:
    raw: dict

    def path(self, *keys) -> Path:
        v = self.raw
        for k in keys:
            v = v[k]
        return ROOT / v

    def source(self, name: str) -> dict:
        return self.raw["sources"][name]

    def contract_dir(self, source: str) -> Path:
        return self.path("paths", "contract_dir") / source

    def labels_path(self, source: str) -> Path:
        return self.path("paths", "labels_dir") / source / "labels.parquet"

    def artifacts_dir(self, source: str) -> Path:
        return self.path("paths", "artifacts_dir") / source

    @property
    def params(self) -> dict:
        return self.raw["params"]

    @property
    def train_end(self) -> int:
        return to_epoch(self.raw["split"]["train_end"])

    @property
    def valid_end(self) -> int:
        return to_epoch(self.raw["split"]["valid_end"])

    def split_of(self, alloc_ts: int) -> str:
        if alloc_ts < self.train_end:
            return "train"
        if alloc_ts < self.valid_end:
            return "validation"
        return "test"

    def split_dict(self) -> dict:
        return {"train_end": self.raw["split"]["train_end"], "valid_end": self.raw["split"]["valid_end"],
                "train_end_epoch": self.train_end, "valid_end_epoch": self.valid_end}


def load(path: Path | None = None) -> Config:
    with open(path or CONFIG_PATH, "rb") as f:
        return Config(tomllib.load(f))
