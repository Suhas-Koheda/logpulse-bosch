"""Database and file-scan boundary.

Application code uses this module instead of importing a database driver.  The
current backend is DuckDB; its SQL dialect is intentionally not promised to be
portable across other databases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class QueryResult(Protocol):
    def df(self): ...

    def fetchall(self) -> list[Any]: ...

    def fetchone(self) -> Any: ...

    def to_arrow_table(self): ...


class Connection(Protocol):
    def execute(self, query: str, params: Any = None) -> QueryResult: ...

    def register(self, name: str, value: Any) -> None: ...

    def unregister(self, name: str) -> None: ...

    def sql(self, query: str) -> QueryResult: ...

    def close(self) -> None: ...


def connect() -> Connection:
    """Create a backend connection without exposing its driver to callers."""
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise RuntimeError("DuckDB backend is not installed") from exc
    return duckdb.connect()  # type: ignore[return-value]


def sql_literal(value: str | Path) -> str:
    """Quote a string value for a SQL statement."""
    return "'" + str(value).replace("'", "''") + "'"


def scan(path: str | Path) -> str:
    """Backend scan expression for a Parquet file.

    Keep this behind ``storage``; other backends can provide a different scan
    expression. The currently shipped backend scans Parquet with DuckDB.
    """
    return f"read_parquet({sql_literal(str(Path(path)))})"
