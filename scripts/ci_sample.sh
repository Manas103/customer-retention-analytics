#!/usr/bin/env bash
# Smoke run of every stage on the committed sample (real rows, ~8% of the data): dbt build with all
# data tests, then each analysis with reduced bootstrap counts. Outputs go to sample_out/, never docs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export CRA_DUCKDB="${CRA_DUCKDB:-data/sample_warehouse.duckdb}"
export CRA_OUT="${CRA_OUT:-sample_out}"
export PYTHONIOENCODING=utf-8
mkdir -p "$CRA_OUT"
$PY scripts/build_warehouse.py --sample
$PY scripts/run_quality.py
$PY scripts/run_segments.py
$PY scripts/run_churn.py --boot 50 --capacity 50
$PY -W ignore scripts/run_clv.py --boot 50
$PY -W ignore scripts/run_forecast.py --quick --products 5 --min-week-share 0.5 --boot 50
$PY scripts/run_hypothesis_tests.py
# the sample's data-quality counts are pure SQL and must match the committed copy exactly
diff -u docs/sample/data_quality_output.txt "$CRA_OUT/data_quality_output.txt"
echo "sample smoke run: every stage ok"
