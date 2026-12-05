#!/usr/bin/env python3
"""combines the per-seed held-out allotype scores into one mean-logit ensemble, heldout_ensemble_A_groove.csv.gz, and exits 69 from a clone because it reads the published workspace."""
import os
import sys

import pandas as pd

from .common import DATA, RESULTS, log
from ..paths import require_published_workspace

SEEDS = [20261006, 20261007, 20261008]
TAG = "A_groove"


def build(tag=TAG, seeds=SEEDS):
    frames, per_seed = [], {}
    for sd in seeds:
        f = f"{RESULTS}/heldout_{tag}_s{sd}.csv.gz"
        if not os.path.exists(f):
            sys.exit(f"FATAL: missing per-seed held-out scores {f}")
        D = pd.read_csv(f)
        D["peptide"] = D.peptide.astype(str)
        frames.append(D.set_index("peptide")[["score_DQ2.5", "score_DQ8"]]
                      .rename(columns=lambda c: f"{c}_s{sd}"))
        per_seed[str(sd)] = len(D)
    M = pd.concat(frames, axis=1)
    n_before = len(M)
    M = M.dropna()
    if len(M) != n_before:
        log(f"[{tag}] {n_before - len(M)} peptides not scored by every seed; "
            f"the ensemble uses the {len(M)} common to all")
    sc = pd.DataFrame({
        "score_DQ2.5": M[[f"score_DQ2.5_s{s}" for s in seeds]].mean(axis=1),
        "score_DQ8": M[[f"score_DQ8_s{s}" for s in seeds]].mean(axis=1)})
    return sc, per_seed


def main():
    require_published_workspace(
        "mimiq heldout-ensemble", DATA,
        "combines the per-seed held-out allotype scores into one ensemble")
    sc, per_seed = build()
    out = f"{RESULTS}/heldout_ensemble_{TAG}.csv.gz"
    sc.reset_index().to_csv(out, index=False, compression="gzip")
    log(f"wrote {out}: {len(sc):,} peptides, rows per seed {per_seed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
