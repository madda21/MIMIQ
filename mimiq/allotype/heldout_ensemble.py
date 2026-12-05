#!/usr/bin/env python3
"""Combine the per-seed held-out allotype scores into one mean-logit ensemble.

Produces: the held-out ensemble that `allotype_cutoffs.py` reads to set the
    published cutoffs, and that `paired_floors.py`'s evaluation frame derives
    from. Not itself a figure or table in the paper.

A READER CANNOT RUN THIS, AND DOES NOT NEED TO. Its inputs are the three
per-seed held-out score files in the authors' workspace, which are not in the
repository, so it exits 69 from a clone. Its output IS in the repository, as
reference/heldout_ensemble_A_groove.csv.gz, and that file is what
`mimiq allotype-cutoffs` reads. This module is here for the same reason the
training code is: it is how a shipped file was made, and a reader checking
provenance needs to see it even though the pipeline never asks them to run it.
Inputs:  $MIMIQ_ALLOTYPE_ROOT/analysis/allotype_v8/results/
             heldout_A_groove_s{20261006,20261007,20261008}.csv.gz
Outputs: $MIMIQ_ALLOTYPE_ROOT/analysis/allotype_v8/results/
             heldout_ensemble_A_groove.csv.gz
Run:     mimiq heldout-ensemble

Side effects: none beyond the output file. Exits 69 if the paper's workspace is
absent, which is the normal case outside the authors' machine.

The ensemble rule is the MEAN LOGIT across the three seeds, applied to the
peptides every seed scored. A peptide missing from any seed is dropped rather
than averaged over fewer seeds, so every row is a three-seed mean.
"""
import os
import sys

import pandas as pd

from .common import DATA, RESULTS, log
from ..paths import require_published_workspace

SEEDS = [20261006, 20261007, 20261008]
TAG = "A_groove"


def build(tag=TAG, seeds=SEEDS):
    """Mean-logit ensemble over `seeds`; returns the frame and the per-seed row counts.

    Peptides not scored by every seed are dropped, not averaged over fewer.
    """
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
