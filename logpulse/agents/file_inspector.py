"""Bounded directory listing and text-sampling tools for profile drafting."""
from __future__ import annotations

from pathlib import Path

TEXT_EXTENSIONS = {".log", ".txt", ".csv", ".md", ".json", ".yaml", ".yml", ".xml"}
MAX_FILES = 40
MAX_SAMPLE_BYTES = 6000


class FileInspector:
    """List a supplied dataset folder and sample only selected, in-folder text files."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def _safe(self, relative):
        p = (self.root / relative).resolve()
        p.relative_to(self.root)
        if not p.is_file():
            raise FileNotFoundError(relative)
        return p

    def ls(self) -> list[dict]:
        rows = []
        for p in sorted(self.root.rglob("*"), key=lambda x: str(x).lower()):
            rel = p.relative_to(self.root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if p.is_dir():
                continue
            rows.append({"path": str(rel), "bytes": p.stat().st_size,
                         "kind": p.suffix.lower().lstrip(".") or "file",
                         "readable_text": p.suffix.lower() in TEXT_EXTENSIONS})
            if len(rows) >= MAX_FILES:
                break
        return rows

    def read_sample(self, relative: str) -> str:
        p = self._safe(relative)
        if p.suffix.lower() not in TEXT_EXTENSIONS:
            raise ValueError(f"not an approved text file: {relative}")
        with p.open("rb") as f:
            raw = f.read(MAX_SAMPLE_BYTES)
        text = raw.decode("utf-8", "replace")
        if "\ufffd" in text[:1000]:
            raise ValueError(f"file does not look like UTF-8 text: {relative}")
        return text[:MAX_SAMPLE_BYTES].rstrip()
