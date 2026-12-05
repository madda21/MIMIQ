#!/usr/bin/env bash
# MIMIQ SMOKE DEMO -- Model 1 only. CPU, scikit-learn.
#
# What it proves: the install works, the processing model unpickles under your
# scikit-learn, and the tiling and feature code produce the scores the authors
# got.
#
# Usage:  examples/run_smoke.sh [OUTDIR]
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
