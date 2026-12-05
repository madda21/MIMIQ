#!/usr/bin/env python3
r"""Compare a MIMIQ run against an expected-output file, numerically.

Usage:
    python tests/compare_output.py OBSERVED.csv EXPECTED.csv [options]

    --spec SPEC.json   JSON holding key, atol, rtol and per-column columns
    --key COLUMN       key column; repeat for a compound key
                       (default: peptide)
    --atol F           absolute tolerance everywhere (default 0.05)
    --rtol F           relative tolerance everywhere (default 1e-3)
    --quiet            suppress the per-column table

Example:
    python tests/compare_output.py out/full/allotype_scored.csv \
        tests/golden/full_allotype_scored.csv --spec tests/golden/full.json

Both files are CSVs with a header and must share the key column or columns.
Rows are aligned on the key, so order never matters. A column in the expected
file and absent from the observed one fails; an extra one is noted and ignored.

Key columns must match exactly; a numeric column passes if either its maximum
absolute or its maximum relative deviation is within tolerance. The maximum
absolute deviation is printed for every numeric column, pass or fail. Exits 1
on any failure, 0 otherwise.

Expect non-zero deviations across hardware: Models 2 and 3 run float
inference through ESM-2 and the reduction order depends on the backend. The
tolerances in tests/golden/ were measured on that, not chosen.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

# Defaults. See tests/golden/README for how these were measured.
DEFAULT_ATOL = 0.05
DEFAULT_RTOL = 1e-3


def _load(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        sys.exit(f"FATAL: {path} does not exist. Did the run write it?")
    except Exception as e:                                  # noqa: BLE001
        sys.exit(f"FATAL: cannot read {path}: {type(e).__name__}: {e}")


def _fmt(x):
    if x is None:
        return "   --    "
    return f"{x:9.3e}"


def compare(obs, exp, key, atol, rtol, per_col, verbose=True):
    """Return (ok, findings). Prints a per-column table when verbose."""
    findings = []

    # columns present
    missing = [c for c in exp.columns if c not in obs.columns]
    extra = [c for c in obs.columns if c not in exp.columns]
    if missing:
        findings.append(f"columns missing from the observed output: {missing}")
    if extra:
        findings.append(f"NOTE unexpected extra columns (ignored): {extra}")

    # keys
    for k in key:
        if k not in obs.columns or k not in exp.columns:
            findings.append(f"key column {k!r} absent (observed={k in obs.columns}, "
                            f"expected={k in exp.columns})")
    hard = [f for f in findings if not f.startswith("NOTE")]
    if hard:
        return False, findings

    if len(obs) != len(exp):
        findings.append(f"row count {len(obs)}, expected {len(exp)}")

    ko = obs[key].astype(str).agg("\x1f".join, axis=1)
    ke = exp[key].astype(str).agg("\x1f".join, axis=1)
    only_obs, only_exp = set(ko) - set(ke), set(ke) - set(ko)
    if only_obs or only_exp:
        findings.append(
            f"key sets differ: {len(only_obs)} only in observed, "
            f"{len(only_exp)} only in expected")
        for s in list(only_exp)[:5]:
            findings.append(f"    expected but absent: {s.replace(chr(31), ' | ')}")
        for s in list(only_obs)[:5]:
            findings.append(f"    present but unexpected: {s.replace(chr(31), ' | ')}")
        return False, findings

    # align on the key so row order never matters
    o = obs.assign(_k=ko).set_index("_k").loc[ke.tolist()]
    e = exp.assign(_k=ke).set_index("_k")

    rows, failed = [], []
    for c in exp.columns:
        if c in key:
            rows.append((c, "key", None, None, "exact"))
            continue
        ec, oc = e[c], o[c]
        if pd.api.types.is_numeric_dtype(ec) and pd.api.types.is_numeric_dtype(oc):
            ev, ov = ec.to_numpy(float), oc.to_numpy(float)
            both_nan = np.isnan(ev) & np.isnan(ov)
            diff = np.abs(ov - ev)
            diff[both_nan] = 0.0
            nan_mismatch = int((np.isnan(ev) ^ np.isnan(ov)).sum())
            maxabs = float(np.nanmax(diff)) if diff.size else 0.0
            denom = np.maximum(np.abs(ev), 1e-12)
            rel = np.where(both_nan, 0.0, diff / denom)
            maxrel = float(np.nanmax(rel)) if rel.size else 0.0
            ca = per_col.get(c, {}).get("atol", atol)
            cr = per_col.get(c, {}).get("rtol", rtol)
            ok = (maxabs <= ca or maxrel <= cr) and nan_mismatch == 0
            note = f"atol={ca:g}"
            if nan_mismatch:
                note += f" NaN-mismatch={nan_mismatch}"
            rows.append((c, "num", maxabs, maxrel, note if ok else note + " FAIL"))
            if not ok:
                failed.append(c)
                findings.append(
                    f"column {c!r}: max abs deviation {maxabs:.6g} and max rel "
                    f"{maxrel:.6g} exceed atol={ca:g} / rtol={cr:g}"
                    + (f"; {nan_mismatch} NaN mismatches" if nan_mismatch else ""))
        else:
            ne = int((ec.astype(str).to_numpy() != oc.astype(str).to_numpy()).sum())
            rows.append((c, "str", None, None, "exact" if ne == 0 else f"{ne} differ FAIL"))
            if ne:
                failed.append(c)
                findings.append(f"column {c!r}: {ne} of {len(ec)} string values differ")

    if verbose:
        w = max(len(r[0]) for r in rows)
        print(f"{'column':<{w}}  kind  {'max |obs-exp|':>13}  {'max rel':>9}  tolerance")
        print("-" * (w + 48))
        for c, kind, ma, mr, note in rows:
            print(f"{c:<{w}}  {kind:<4}  {_fmt(ma):>13}  {_fmt(mr):>9}  {note}")
        print("-" * (w + 48))
        nums = [r[2] for r in rows if r[1] == "num" and r[2] is not None]
        if nums:
            worst = max(rows, key=lambda r: (r[2] if r[1] == "num" and r[2] is not None else -1))
            print(f"rows {len(o)}   numeric columns {len(nums)}   "
                  f"worst column {worst[0]!r} at {worst[2]:.3e}")

    return (not failed) and not [f for f in findings if not f.startswith("NOTE")], findings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("observed")
    ap.add_argument("expected")
    ap.add_argument("--key", action="append", default=None,
                    help="key column; repeat for a compound key (default: peptide)")
    ap.add_argument("--atol", type=float, default=None)
    ap.add_argument("--rtol", type=float, default=None)
    ap.add_argument("--spec", default="", help="JSON file of per-column tolerances")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    spec = json.load(open(a.spec)) if a.spec else {}
    key = a.key or spec.get("key") or ["peptide"]
    atol = a.atol if a.atol is not None else spec.get("atol", DEFAULT_ATOL)
    rtol = a.rtol if a.rtol is not None else spec.get("rtol", DEFAULT_RTOL)
    per_col = spec.get("columns", {})

    obs, exp = _load(a.observed), _load(a.expected)
    print(f"observed : {a.observed}  ({len(obs)} rows, {len(obs.columns)} cols)")
    print(f"expected : {a.expected}  ({len(exp)} rows, {len(exp.columns)} cols)")
    print(f"key      : {key}\n")

    ok, findings = compare(obs, exp, key, atol, rtol, per_col, verbose=not a.quiet)

    notes = [f for f in findings if f.startswith("NOTE")]
    probs = [f for f in findings if not f.startswith("NOTE")]
    if notes:
        print("\n" + "\n".join(notes))
    if ok:
        print("\nPASS -- every column agrees within tolerance.")
        return 0
    print("\nFAIL")
    for f in probs:
        print("  " + f)
    print("\nIf the deviations are small but just over tolerance, your backend "
          "differs from the one the expected file was produced on; re-run with "
          "--atol to see how far off it is. If a key set differs, the pipeline "
          "selected different peptides and that is a real failure, not numerics.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
