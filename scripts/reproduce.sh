#!/usr/bin/env bash
# Download the data (checksum-verified), build the warehouse with every data test, and regenerate
# every number in README.md, FINDINGS.md and DESIGN.md into $CRA_OUT (default repro_out/).
# Deterministic outputs must match docs/ exactly; only the "time" lines in forecast_output.txt differ.
#   scripts/reproduce.sh                 # about 3 minutes plus the download
#   CRA_OUT=docs scripts/reproduce.sh    # refresh the committed outputs
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export CRA_OUT="${CRA_OUT:-repro_out}"
export PYTHONIOENCODING=utf-8
mkdir -p "$CRA_OUT"
$PY scripts/download_data.py
$PY scripts/build_warehouse.py
$PY scripts/run_quality.py
$PY scripts/run_segments.py
$PY scripts/run_churn.py
$PY -W ignore scripts/run_clv.py
$PY -W ignore scripts/run_forecast.py
$PY scripts/run_hypothesis_tests.py
if [ "$CRA_OUT" != "docs" ]; then
  for f in docs/*_output.txt; do
    b=$(basename "$f")
    [ -f "$CRA_OUT/$b" ] || continue   # e.g. test_output.txt comes from pytest, not from this script
    if diff -q <(grep -v ' s$' "$f") <(grep -v ' s$' "$CRA_OUT/$b") >/dev/null; then echo "match: $b"; else echo "DIFFERS: $b"; fi
  done
fi
