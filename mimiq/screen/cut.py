#!/usr/bin/env python3
"""keeps the top-scoring tiled windows and writes them out as peptides with their coordinates."""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

VALID = set("ACDEFGHIKLMNPQRSTVWY")
PEP_LEN, STEP = 15, 3
_S = None
_THR = 0.0


def _init(path, thr):
    global _S, _THR
    _S = np.load(path, mmap_mode="r")
    _THR = thr


def read_fasta(path):
    acc, buf = None, []
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    yield acc, "".join(buf)
                acc = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        yield acc, "".join(buf)


def starts_for(seq):
    last = len(seq) - PEP_LEN
    if last < 0:
        return []
    if set(seq) <= VALID:
        return list(range(0, last + 1, STEP))
    return [s for s in range(0, last + 1, STEP)
            if set(seq[s:s + PEP_LEN]) <= VALID]


def work(job):
    off0, items = job
    total = sum(i[2] for i in items)
    block = np.asarray(_S[off0:off0 + total])
    out, pos, bad = [], 0, 0
    for acc, seq, n in items:
        if n == 0:
            continue
        sc = block[pos:pos + n]
        pos += n
        st = starts_for(seq)
        if len(st) != n:
            bad += 1
            continue
        hits = np.nonzero(sc >= _THR)[0]
        for i in hits:
            s = st[i]
            out.append((seq[s:s + PEP_LEN], acc, s + 1, float(sc[i])))
    return out, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fasta",
                    help="the same FASTA stage 1 used")
    ap.add_argument("scores_npy",
                    help="stage 1's scores.npy")
    ap.add_argument("out_csv",
                    help="written with the header peptide,protein_id,start,prefilter_score")
    ap.add_argument("--index", required=True,
                    help="stage-1 protein_index.csv: protein_id,n_windows,offset")
    ap.add_argument("--pct", type=float, required=True,
                    help="percentile to cut at, 0-100 (required)")
    ap.add_argument("--thr", type=float, default=None,
                    help="explicit score threshold; overrides --pct estimation")
    ap.add_argument("--workers", type=int, default=0,
                    help="worker processes, 0 for every core (default 0)")
    ap.add_argument("--chunk-proteins", type=int, default=2000,
                    help="proteins per worker task (default 2000)")
    ap.add_argument("--already-scored", default="",
                    help="skip peptides in this file's peptide column")
    args = ap.parse_args()
    nw = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))

    S = np.load(args.scores_npy, mmap_mode="r")
    n_win = len(S)
    if args.thr is not None:
        thr = float(args.thr)
        src = "given"
    else:
        blocks, BS, NB = [], 200_000, 120
        for i in range(NB):
            a = int(i * (n_win - BS) / max(1, NB - 1))
            blocks.append(np.asarray(S[a:a + BS]))
        thr = float(np.percentile(np.concatenate(blocks), 100 - args.pct))
        src = "sampled"
        del blocks
    del S
    print(f"[provenance] fasta   : {args.fasta}", file=sys.stderr)
    print(f"[provenance] scores  : {args.scores_npy}", file=sys.stderr)
    print(f"[provenance] index   : {args.index}", file=sys.stderr)
    print(f"[provenance] out     : {args.out_csv}", file=sys.stderr)
    print(f"{n_win:,} windows | top {args.pct}% threshold >= {thr:.10f} ({src}) "
          f"| workers {nw}", file=sys.stderr)

    def jobs():
        fh = open(args.index, newline="")
        rd = csv.reader(fh)
        hdr = next(rd)
        assert hdr[:3] == ["protein_id", "n_windows", "offset"], f"bad index header: {hdr}"
        buf, off0, seen = [], None, 0
        for acc, seq in read_fasta(args.fasta):
            try:
                row = next(rd)
            except StopIteration:
                sys.exit(f"FATAL: index exhausted at FASTA record {seen:,} ({acc}); "
                         f"the index does not describe this FASTA")
            if row[0] != acc:
                sys.exit(f"FATAL: order mismatch at record {seen:,}: "
                         f"FASTA has {acc!r}, index has {row[0]!r}")
            k, off = int(row[1]), int(row[2])
            if off0 is None:
                off0 = off
            buf.append((acc, seq, k))
            seen += 1
            if len(buf) >= args.chunk_proteins:
                yield (off0, buf)
                buf, off0 = [], None
        if buf:
            yield (off0, buf)
        if next(rd, None) is not None:
            sys.exit("FATAL: index has more records than the FASTA")
        fh.close()
        print(f"[check] {seen:,} FASTA records matched the index one for one",
              file=sys.stderr)

    t0, done, n, nbad = time.time(), 0, 0, 0
    uniq, prots = set(), set()
    lo = hi = None
    with open(args.out_csv, "w") as out:
        out.write("peptide,protein_id,start,prefilter_score\n")
        with mp.Pool(nw, initializer=_init, initargs=(args.scores_npy, thr)) as pool:
            for got, bad in pool.imap_unordered(work, jobs(), chunksize=1):
                nbad += bad
                for pep, acc, st, sc in got:
                    out.write(f"{pep},{acc},{st},{sc:.6f}\n")
                    uniq.add(pep)
                    prots.add(acc)
                    lo = sc if lo is None or sc < lo else lo
                    hi = sc if hi is None or sc > hi else hi
                n += len(got)
                done += args.chunk_proteins
                if done % 5000000 < args.chunk_proteins:
                    print(f"  ~{done:,} proteins | {n:,} kept | {len(uniq):,} unique "
                          f"({(time.time()-t0)/60:.1f} min)", file=sys.stderr, flush=True)

    print(f"\nwrote {n:,} peptides -> {args.out_csv} "
          f"({(time.time()-t0)/60:.1f} min)", file=sys.stderr)
    print(f"  unique sequences : {len(uniq):,}", file=sys.stderr)
    print(f"  distinct proteins: {len(prots):,}", file=sys.stderr)
    print(f"  score range      : {lo:.4f} - {hi:.4f}", file=sys.stderr)
    print(f"  proteins skipped on tiling mismatch: {nbad:,}", file=sys.stderr)

    if args.already_scored and os.path.exists(args.already_scored):
        done_set = set(pd.read_csv(args.already_scored, usecols=["peptide"])
                       .peptide.astype(str).str.upper())
        new = len(uniq - done_set)
        print(f"\n  already scored   : {len(uniq & done_set):,}", file=sys.stderr)
        print(f"  NEW to score     : {new:,}", file=sys.stderr)
    else:
        new = len(uniq)
    print(f"\n  STAGE 2 COST at 666 pep/s: {new/666/3600:.1f} GPU-hours "
          f"= ~{128*new/666/3600:.0f} SBU", file=sys.stderr)


if __name__ == "__main__":
    main()
