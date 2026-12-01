"""Load raw transactions into DuckDB, then `dbt build` (seed, models, and every data test).

    python scripts/build_warehouse.py                 # full data -> data/warehouse.duckdb
    python scripts/build_warehouse.py --sample        # committed sample -> data/sample_warehouse.duckdb
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra import paths, warehouse  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    src = paths.SAMPLE_PARQUET if args.sample else paths.RAW_PARQUET
    if args.sample and "CRA_DUCKDB" not in os.environ:
        os.environ["CRA_DUCKDB"] = str(paths.ROOT / "data" / "sample_warehouse.duckdb")
    db = paths.duckdb_path()
    n = warehouse.load_raw(src, db)
    print(f"loaded {n:,} raw rows from {src.name} into {db}")
    return warehouse.dbt("build", db=db)


if __name__ == "__main__":
    raise SystemExit(main())
