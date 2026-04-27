import os
import sqlite3
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent


def _resolve_existing_path(candidates, label):
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    checked = "\n - ".join(str(candidate) for candidate in candidates if candidate)
    raise FileNotFoundError(f"Missing required {label}. Checked:\n - {checked}")


def resolve_db_path():
    override = os.environ.get("PATIENT_EVIDENCE_DB")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.extend(
        [
            REPO_ROOT / "data" / "patient_evidence.db",
            WORKSPACE_ROOT / "data" / "patient_evidence.db",
            Path("/mnt/c/Users/user/data/patient_evidence.db"),
            Path("/mnt/d/Users/user/data/patient_evidence.db"),
            Path(r"C:\Users\user\data\patient_evidence.db"),
            Path(r"D:\Users\user\data\patient_evidence.db"),
        ]
    )
    return _resolve_existing_path(candidates, "patient evidence database")


def inspect(db_path=None):
    resolved_db_path = Path(db_path) if db_path is not None else resolve_db_path()
    conn = sqlite3.connect(resolved_db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    print(f"Database: {resolved_db_path}")
    print(f"Tables: {tables}")

    for name in tables:
        print(f"\n--- {name} ---")
        df = pd.read_sql_query(f"SELECT * FROM {name} LIMIT 5", conn)
        print(df)
    conn.close()
    return tables


if __name__ == "__main__":
    inspect()
