#!/usr/bin/env bash
# MIMIQ FULL DEMO -- all three models, end to end, on 12 microbial proteins and
# the 9 human proteins they mimic.
#
# REQUIRES ESM-2 650M (2.43 GB). Fetch and verify it once:
#     scripts/download_esm2.sh
#     export MIMIQ_ESM2_DIR=$PWD/esm2_t33_650M_UR50D_08e4846e
#
# Stages, which are the published pipeline's own stages at demo scale:
#   1  Model 1   tile into 15-mers (step 3) and score processing
#   2            keep the top-scoring windows at the published threshold
#   3  Model 2   presentation score, 5-seed mean logit
#   4            exact 9-mer core matches against the human proteins
#   5  Model 2   score the human windows, apply the low-complexity filter
#   6  Model 3   allotype-resolved score for DQ2.5 and DQ8
#
# Usage:  examples/run_full.sh [OUTDIR]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT="${1:-$HERE/out/full}"
mkdir -p "$OUT"

if [[ -z "${MIMIQ_ESM2_DIR:-}" ]]; then
  echo "MIMIQ_ESM2_DIR is not set. Run scripts/download_esm2.sh first," >&2
  echo "then: export MIMIQ_ESM2_DIR=<that directory>" >&2
  exit 2
fi

echo "MIMIQ full demo"
echo "  microbial input : $HERE/demo_bacterial.faa"
echo "  human input     : $HERE/demo_human.fasta"
echo "  ESM-2           : $MIMIQ_ESM2_DIR"
echo "  output          : $OUT"
echo

cd "$ROOT"
PY=python
THR=0.9161748290061951          # the published 5% cut

echo "[1/6] Model 1: tile and score processing"
$PY -m mimiq.screen.tile_and_filter \
    "$HERE/demo_bacterial.faa" "$ROOT/models/processing/prefilter_v3_model.pkl" \
    "$OUT/stage1" --step 3 --workers 1

echo "[2/6] cut at the published threshold $THR"
$PY -m mimiq.screen.cut \
    "$HERE/demo_bacterial.faa" "$OUT/stage1/scores.npy" "$OUT/windows.csv" \
    --index "$OUT/stage1/protein_index.csv" --pct 5 --thr "$THR" --workers 1

echo "[3/6] Model 2: presentation score (5-seed mean logit)"
$PY -m mimiq.presentation.score \
    "$OUT/windows.csv" "$ROOT/models/presentation" "$OUT/dq_scored.csv" \
    --batch-size 64

echo "[4/6] exact 9-mer human matches"
$PY -m mimiq.screen.human_match \
    "$OUT/dq_scored.csv" "$HERE/demo_human.fasta" "$OUT/match" \
    --workers 1 --null-reps 1

echo "[5/6] Model 2: score the human side"
$PY -m mimiq.screen.human_score \
    "$OUT/match/proteome_mimicry_hits.csv" "$HERE/demo_human.fasta" \
    "$ROOT/models/presentation" "$OUT/hits_with_human_dq.csv" \
    --max-run 3 --batch-size 64

echo "[6/6] Model 3: allotype-resolved score, DQ2.5 and DQ8"
$PY -m mimiq.allotype.score \
    "$OUT/hits_with_human_dq.csv" "$OUT/allotype_scored.csv" \
    --batch 64 --report-json "$OUT/allotype_report.json"

echo
echo "================================================================"
echo "Checking every stage against its expected output"
echo "================================================================"
# All four comparisons run even if an earlier one fails, so a mismatch at one
# stage does not hide the state of the others -- which stage first diverges is
# the whole diagnostic. `set -e` would stop at the first, so the exit status is
# collected by hand and re-raised at the end.
FAILED=""
check () {                      # check LABEL OBSERVED EXPECTED SPEC
    echo
    echo "--- $1"
    if $PY "$ROOT/tests/compare_output.py" "$2" "$3" --spec "$4"; then
        echo "    PASS  $1"
    else
        echo "    FAIL  $1"
        FAILED="$FAILED $1"
    fi
}

check "stage 2  screen.cut"          "$OUT/windows.csv" \
      "$ROOT/tests/golden/full_windows.csv"            "$ROOT/tests/golden/smoke.json"
check "stage 3  presentation.score"  "$OUT/dq_scored.csv" \
      "$ROOT/tests/golden/full_dq_scored.csv"          "$ROOT/tests/golden/dq_scored.json"
check "stage 5  screen.human_score"  "$OUT/hits_with_human_dq.csv" \
      "$ROOT/tests/golden/full_hits_with_human_dq.csv" "$ROOT/tests/golden/full.json"
check "stage 6  allotype.score"      "$OUT/allotype_scored.csv" \
      "$ROOT/tests/golden/full_allotype_scored.csv"    "$ROOT/tests/golden/full.json"

echo
if [[ -n "$FAILED" ]]; then
    echo "FAILED:$FAILED"
    exit 1
fi
echo "All four stages match their expected output."
