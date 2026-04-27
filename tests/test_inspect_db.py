import sqlite3
from pathlib import Path

from core.inspect_db import inspect, resolve_db_path


def test_resolve_db_path_uses_override(monkeypatch, tmp_path):
    db_path = tmp_path / "patient_evidence.db"
    sqlite3.connect(db_path).close()

    monkeypatch.setenv("PATIENT_EVIDENCE_DB", str(db_path))

    assert resolve_db_path() == db_path


def test_inspect_reads_tables_from_resolved_db(tmp_path, capsys):
    db_path = tmp_path / "patient_evidence.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE studies (id INTEGER PRIMARY KEY, title TEXT)")
    conn.execute("INSERT INTO studies (title) VALUES (?)", ("Trial Alpha",))
    conn.commit()
    conn.close()

    tables = inspect(db_path)
    captured = capsys.readouterr()

    assert tables == ["studies"]
    assert f"Database: {Path(db_path)}" in captured.out
    assert "Tables: ['studies']" in captured.out
    assert "Trial Alpha" in captured.out
