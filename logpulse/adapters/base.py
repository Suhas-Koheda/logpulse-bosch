"""Adapter interface. One adapter per log source; everything downstream only sees the contract tables.

To add a source on Day 2: subclass Adapter, implement parse_chunk() and the NameNode-style hooks, register it
in adapters/__init__.py and add a [sources.<name>] block to config/logpulse.toml.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import pyarrow as pa

# events contract, version 1
EVENTS_SCHEMA = pa.schema([
    ("event_id", pa.string()),
    ("ts", pa.int64()),
    ("line_no", pa.int64()),
    ("component", pa.string()),
    ("severity_raw", pa.string()),
    ("thread_id", pa.string()),
    ("body", pa.string()),
    ("template_id", pa.string()),
    ("params", pa.list_(pa.string())),
    ("block_ids", pa.list_(pa.string())),
])

REJECT_SCHEMA = pa.schema([("line_no", pa.int64()), ("reason", pa.string()), ("raw", pa.string())])


class Adapter(ABC):
    name: str

    def __init__(self, cfg, source_cfg: dict):
        self.cfg = cfg
        self.scfg = source_cfg
        self.catalog = json.loads((cfg.path("sources", self.name, "catalog")).read_text())

    # ---- parsing ----
    @abstractmethod
    def chunk_tasks(self) -> list[tuple]:
        """Byte-range (or file) chunks to parse in parallel; order defines line order."""

    @staticmethod
    @abstractmethod
    def parse_chunk(task: tuple) -> tuple[pa.Table, list, int]:
        """Return (events table without event_id/line_no but with local_line, rejects [(local_line, reason, raw)], n_lines)."""

    @abstractmethod
    def event_id_prefix(self) -> str:
        """event_id = prefix + line_no (source + file + line number)."""

    # ---- source semantics used by the table builders ----
    alloc_template: str            # starts a session (block allocation)
    confirm_template: str          # replica confirmation carrying node identity
    node_templates: dict           # template_id -> regex extracting the node from body
    delete_templates: list         # lines counted in cluster delete_share
    anomaly_only_templates: list   # used only to compute labels.reveal_ts

    @abstractmethod
    def load_labels(self) -> pa.Table:
        """block_id, label (0/1), type (nullable int) from the source's label files."""


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
