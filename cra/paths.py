"""Where things live. CRA_DUCKDB and CRA_OUT override the warehouse file and the output folder,
so the CI sample run and the full run never write over each other."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PARQUET = ROOT / "data" / "raw" / "online_retail_ii.parquet"
SAMPLE_PARQUET = ROOT / "sample" / "online_retail_ii_sample.parquet"
WAREHOUSE_DIR = ROOT / "warehouse"


def duckdb_path() -> Path:
    return Path(os.environ.get("CRA_DUCKDB", ROOT / "data" / "warehouse.duckdb"))


def out_dir() -> Path:
    p = Path(os.environ.get("CRA_OUT", ROOT / "docs"))
    p.mkdir(parents=True, exist_ok=True)
    return p
