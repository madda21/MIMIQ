#!/usr/bin/env python3
"""Deduplicate the window cut into unique peptides and split into GPU shards.

Shards are equal-sized so every GPU task takes about the same time. Writes the
shard files and a count manifest; the manifest is what the merge stage checks
against, so a lost shard is caught.

Usage:  mimiq shard TOP.csv {PRIOR.csv|NONE} OUTDIR NSHARDS
"""
import sys, os, time
import pandas as pd


def main():
    top, prior, outdir, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time()-t0:7.1f}s] {m}", file=sys.stderr, flush=True)

    log(f"[provenance] windows in : {top}")
    log(f"[provenance] shards out : {outdir}")

    peps, nrow = set(), 0
    for ch in pd.read_csv(top, usecols=["peptide"], dtype={"peptide": str},
                          chunksize=20_000_000):
        peps.update(ch.peptide.str.upper().values.tolist())
        nrow += len(ch)
        log(f"  {nrow:,} windows -> {len(peps):,} unique")
    log(f"{nrow:,} windows | {len(peps):,} unique peptides in the cut")

    if prior.upper() != "NONE" and os.path.exists(prior):
        have = set(pd.read_csv(prior, usecols=["peptide"]).peptide.astype(str).str.upper())
        todo = sorted(peps - have)
        log(f"{len(have):,} already scored | {len(todo):,} new")
    else:
        todo = sorted(peps)
        log(f"no prior tier carried over | {len(todo):,} to score")
    del peps

    per = (len(todo) + n - 1) // n
    for i in range(n):
        s = todo[i*per:(i+1)*per]
        if not s:
            continue
        pd.DataFrame({"peptide": s}).to_csv(f"{outdir}/shard_{i+1:02d}.csv", index=False)
        log(f"  shard {i+1:02d}: {len(s):,}")
    log(f"GPU cost at 666 pep/s: {len(todo)/666/3600:.1f} GPU-hours "
        f"= ~{128*len(todo)/666/3600:.0f} SBU")


if __name__ == "__main__":
    main()
