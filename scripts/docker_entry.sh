#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-test}" = "dashboard" ]; then
  bash scripts/ci_sample.sh >/dev/null
  export CRA_DUCKDB=data/sample_warehouse.duckdb CRA_OUT=sample_out
  exec streamlit run dashboard/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
fi
python -m pytest tests -q
bash scripts/ci_sample.sh
