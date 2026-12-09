from pathlib import Path

from logpulse.core import storage


def test_sql_literal_escapes_single_quotes():
    assert storage.sql_literal("a'b") == "'a''b'"


def test_scan_quotes_parquet_path(tmp_path: Path):
    path = tmp_path / "events'1.parquet"
    assert storage.scan(path) == f"read_parquet({storage.sql_literal(str(path))})"


def test_connect_round_trip():
    con = storage.connect()
    try:
        row = con.execute("SELECT 1").fetchone()
    finally:
        con.close()
    assert row == (1,)


def test_database_driver_is_isolated():
    package = Path(__file__).resolve().parents[1] / "logpulse"
    offenders = []
    for path in package.rglob("*.py"):
        if path.name == "storage.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "import duckdb" in text or "from duckdb" in text:
            offenders.append(str(path.relative_to(package)))
    assert offenders == []
