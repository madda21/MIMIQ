#!/usr/bin/env bash
# runs the Model 1 smoke demo on the bundled proteins and checks top_peptides.csv against the golden file.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT="${1:-$HERE/out/smoke}"
mkdir -p "$OUT"

echo "MIMIQ smoke demo"
echo "  input   : $HERE/demo_bacterial.faa"
echo "  weights : $ROOT/models/processing/prefilter_v3_model.pkl"
echo "  output  : $OUT"
echo

cd "$ROOT"
python -m mimiq.screen.tile_and_filter \
    "$HERE/demo_bacterial.faa" \
    "$ROOT/models/processing/prefilter_v3_model.pkl" \
    "$OUT" \
    --step 3 --workers 1 --chunk-proteins 200

echo
echo "Checking against the expected output:"
python "$ROOT/tests/compare_output.py" \
    "$OUT/top_peptides.csv" \
    "$ROOT/tests/golden/smoke_top_peptides.csv" \
    --spec "$ROOT/tests/golden/smoke.json"
