"""Load the raw Parquet into DuckDB and run the dbt project (models + data tests) on top of it."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

from .paths import WAREHOUSE_DIR, duckdb_path


def load_raw(parquet: Path, db: Path) -> int:
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    with duckdb.connect(str(db)) as con:
        con.execute("create schema raw")
        con.execute("create table raw.transactions as select * from read_parquet(?)", [str(parquet)])
        return con.execute("select count(*) from raw.transactions").fetchone()[0]


def dbt(*args: str, db: Path | None = None) -> int:
    """Run dbt against `db`; returns dbt's exit code."""
    env = dict(os.environ, CRA_DUCKDB=str((db or duckdb_path()).resolve()))
    exe = shutil.which("dbt", path=str(Path(sys.executable).parent)) or shutil.which("dbt") or "dbt"
    cmd = [exe, *args, "--project-dir", str(WAREHOUSE_DIR), "--profiles-dir", str(WAREHOUSE_DIR)]
    return subprocess.call(cmd, env=env, cwd=str(WAREHOUSE_DIR))


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(duckdb_path()), read_only=read_only)
