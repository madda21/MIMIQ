#!/usr/bin/env python3
"""Measure exact window counts and GPU cost at candidate cut depths. CPU only.

Percentiles come from a large random sample -- exact sorting of 11.7e9 float32 is
pointless at that sample size -- but the counts above each threshold are exact,
from a full chunked pass.

So the threshold is an estimate and the cost is not. Writes cut_depth.json.

Usage:  mimiq cut-depth <scores.npy> OUTDIR
"""
import sys, os, json
import numpy as np


def main():
    scores_path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    S = np.load(scores_path, mmap_mode="r")
    n = len(S)
    print(f"windows: {n:,}", file=sys.stderr)

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n, size=min(200_000_000, n), replace=False))
    samp = np.asarray(S[idx], dtype="float32"); del idx
    print(f"sampled {len(samp):,} for percentiles", file=sys.stderr)

    CUTS = [1, 2, 5, 10, 15, 20, 25, 50]
    thr = {c: float(np.percentile(samp, 100 - c)) for c in CUTS}
    del samp

    counts = {c: 0 for c in CUTS}
    CH = 200_000_000
    for i in range(0, n, CH):
        blk = np.asarray(S[i:i+CH], dtype="float32")
        for c in CUTS:
            counts[c] += int((blk >= thr[c]).sum())
        del blk
        print(f"  {min(i+CH,n):,} / {n:,}", file=sys.stderr, flush=True)

    # Measured on the 9% run: 533,952,707 windows -> 205,612,662 unique peptides.
    # The accumulation curve saturates with depth, so this is a CEILING on the
    # peptide count and therefore on cost; the true figure is lower.
    DEDUP = 533_952_707 / 205_612_662
    SBU_PER_M = 128 / 2.42          # 2.42M peptides per GPU-hour, 128 SBU per GPU-hour
    RECALL = {5: 0.3128, 10: 0.3957, 25: 0.5723, 50: 0.7596}

    res = {}
    print(f"\n{'cut':>5} {'threshold':>11} {'windows':>16} {'peptides <=':>15} "
          f"{'GPU-h <=':>10} {'SBU <=':>10}  recall", file=sys.stderr)
    for c in CUTS:
        w = counts[c]; u = w / DEDUP; sbu = u/1e6 * SBU_PER_M
        res[c] = dict(threshold=thr[c], windows=w, actual_pct=100*w/n,
                      peptides_ceiling=int(u), gpu_hours_ceiling=u/2.42e6,
                      sbu_ceiling=sbu, recall=RECALL.get(c))
        r = RECALL.get(c)
        print(f"{c:>4}% {thr[c]:>11.6f} {w:>16,} {u/1e6:>14.0f}M {u/2.42e6:>10.0f} "
              f"{sbu:>10,.0f}  {'' if r is None else f'{r*100:.1f}%'}", file=sys.stderr)

    json.dump(res, open(f"{outdir}/cut_depth.json", "w"), indent=2)
    print(f"\n5% threshold: full {thr[5]:.6f} vs 9%-run 0.916467 "
          f"(delta {thr[5]-0.916467:+.6f})", file=sys.stderr)


if __name__ == "__main__":
    main()
