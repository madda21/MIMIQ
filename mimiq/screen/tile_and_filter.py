#!/usr/bin/env python3
r"""Stage 1 of the screen: tile a proteome into 15-mers and score every window
with the processing model (Model 1). CPU only.

Usage:
    mimiq tile FASTA MODEL_PKL OUTDIR [options]

    --step N            tiling stride in residues (default 3)
    --workers N         worker processes, 0 for every core (default 0)
    --chunk-proteins N  proteins per worker task (default 200)
    --global-top N      rows kept in top_peptides.csv (default 2000000)
    --benchmark N       score only N proteins and report the rate

Example:
    mimiq tile demo_bacterial.faa \
        models/processing/prefilter_v3_model.pkl out/stage1 \
        --step 3 --workers 1

Expects a protein FASTA. MODEL_PKL is a pickle holding the fitted classifier
with the flank width and rich-feature flag it was trained with.

Writes into OUTDIR:
    scores.npy         float32, one score per window, in tiling order
    protein_index.csv  protein_id,n_windows,offset
    top_peptides.csv   score,protein_id,start,peptide

Nothing is filtered here. scores.npy holds no sequences and is meaningless
without protein_index.csv and the same FASTA and --step; stage 2 regenerates
the tiling from them, so a different --step misaligns every score.
"""

import argparse
import functools
import heapq
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..processing.train import featurize, VALID

PEP_LEN = 15
_MODEL = None


def _init(model_path, flank, rich):
    """Load the model once per worker, and pin that worker to one BLAS/OpenMP thread.

    THE THREAD LIMIT IS NOT A TUNING CHOICE, IT IS WHAT MAKES THIS STAGE
    TERMINATE. The estimator is a HistGradientBoostingClassifier, whose
    predict_proba opens an OpenMP parallel region per call. Scoring is batched
    per protein, so each call sees a few hundred rows -- far too few to feed one
    thread per core. Left unbounded, libgomp starts a thread for every visible
    core (94 on the machine this was last run on) and they spend their time
    spinning on the region barrier instead of working: the 12-protein demo, which
    is 1,522 windows and about 0.03 s of actual arithmetic, did not finish in 15
    minutes. Capped at one thread it finishes in under ten seconds.

    Parallelism belongs to --workers, which forks processes over chunks of
    proteins. One OpenMP thread per worker means --workers N uses N cores, which
    is what it says it does. Tree-ensemble prediction sums in a fixed order, so
    the thread count cannot change a score; the golden fixture confirms it.
    """
    global _MODEL
    threadpool_limits(1)
    with open(model_path, "rb") as fh:
        _MODEL = pickle.load(fh)
    _MODEL["_flank"], _MODEL["_rich"] = flank, rich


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


def score_chunk(chunk, step=3, topk=200):
    """chunk: list of (acc, seq). Returns (accs, counts, scores, local_top)."""
    m = _MODEL
    clf, flank, rich = m["clf"], m["_flank"], m["_rich"]
    accs, counts, all_scores, local_top = [], [], [], []
    for acc, seq in chunk:
        if len(seq) < PEP_LEN:
            accs.append(acc)
            counts.append(0)
            continue
        spans = [(s, s + PEP_LEN) for s in range(0, len(seq) - PEP_LEN + 1, step)
                 if set(seq[s:s + PEP_LEN]) <= VALID]
        accs.append(acc)
        counts.append(len(spans))
        if not spans:
            continue
        X = featurize([(acc, spans)], {acc: seq}, flank, rich)
        sc = clf.predict_proba(X)[:, 1].astype(np.float32)
        all_scores.append(sc)
        k = min(topk, len(sc))
        for i in np.argpartition(-sc, k - 1)[:k]:
            s0 = spans[i][0]
            local_top.append((float(sc[i]), acc, s0 + 1, seq[s0:s0 + PEP_LEN]))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0, np.float32)
    local_top.sort(reverse=True)
    return accs, counts, scores, local_top[:topk * 4]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fasta")
    ap.add_argument("model_pkl")
    ap.add_argument("outdir")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--chunk-proteins", type=int, default=200)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--benchmark", type=int, default=0,
                    help="score only this many proteins and report the rate")
    ap.add_argument("--global-top", type=int, default=2000000)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    nw = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))
    threadpool_limits(1)        # see _init: the parent loads the model too
    with open(args.model_pkl, "rb") as fh:
        meta = pickle.load(fh)
    flank, rich = meta.get("flank", 6), meta.get("rich", True)
    print(f"model: {meta['n_features']} features, held-out ROC-AUC "
          f"{meta['heldout_roc_auc']:.4f}", file=sys.stderr)
    print(f"workers: {nw} | step {args.step} | chunk {args.chunk_proteins} proteins",
          file=sys.stderr)

    def chunks():
        buf = []
        for i, (acc, seq) in enumerate(read_fasta(args.fasta)):
            buf.append((acc, seq))
            if len(buf) >= args.chunk_proteins:
                yield buf
                buf = []
            if args.benchmark and i + 1 >= args.benchmark:
                break
        if buf:
            yield buf

    scores_path = os.path.join(args.outdir, "scores.npy")
    idx_rows, heap = [], []
    n_prot = n_win = 0
    t0 = time.time()
    parts = []

    # functools.partial, NOT a bare score_chunk: imap passes one argument, so a
    # bare reference silently left score_chunk's step=3 default in force and
    # --step was accepted, echoed above, and then ignored. Stage 2 re-tiles from
    # the FASTA at the step the USER asked for, so any --step other than 3
    # misaligned every score against its window with no error anywhere. The
    # published runs all used the default, so no published number is affected.
    scorer = functools.partial(score_chunk, step=args.step)
    with mp.Pool(nw, initializer=_init, initargs=(args.model_pkl, flank, rich)) as pool:
        for accs, counts, sc, ltop in pool.imap(scorer, chunks(), chunksize=1):
            off = n_win
            for a, c in zip(accs, counts):
                idx_rows.append((a, c, off))
                off += c
            n_prot += len(accs)
            n_win += int(sum(counts))
            parts.append(sc)
            for item in ltop:
                if len(heap) < args.global_top:
                    heapq.heappush(heap, item)
                elif item[0] > heap[0][0]:
                    heapq.heapreplace(heap, item)
            if n_prot % 20000 < args.chunk_proteins:
                el = time.time() - t0
                print(f"  {n_prot:,} proteins | {n_win:,} windows | "
                      f"{n_win/el:,.0f} win/s | {el/60:.1f} min", file=sys.stderr)

    el = time.time() - t0
    rate = n_win / el if el else 0
    print(f"\nscored {n_win:,} windows from {n_prot:,} proteins in {el/60:.1f} min "
          f"({rate:,.0f} windows/s)", file=sys.stderr)

    if args.benchmark:
        TOTAL_PROT = 8705723
        est_win = n_win / max(1, n_prot) * TOTAL_PROT
        print(f"\nPROJECTION for the full catalogue ({TOTAL_PROT:,} proteins):",
              file=sys.stderr)
        print(f"  windows ~{est_win/1e6:,.0f}M | wall time ~{est_win/rate/3600:.1f} h "
              f"on {nw} cores", file=sys.stderr)
        return

    allsc = np.concatenate(parts)
    np.save(scores_path, allsc)
    pd.DataFrame(idx_rows, columns=["protein_id", "n_windows", "offset"]).to_csv(
        os.path.join(args.outdir, "protein_index.csv"), index=False)
    top = sorted(heap, reverse=True)
    pd.DataFrame(top, columns=["score", "protein_id", "start", "peptide"]).to_csv(
        os.path.join(args.outdir, "top_peptides.csv"), index=False)
    print(f"\nwrote {scores_path} ({allsc.nbytes/1e9:.1f} GB), protein_index.csv, "
          f"top_peptides.csv ({len(top):,} rows)", file=sys.stderr)
    q = np.percentile(allsc, [50, 90, 99, 99.9])
    print(f"score distribution: median {q[0]:.4f} | p90 {q[1]:.4f} | "
          f"p99 {q[2]:.4f} | p99.9 {q[3]:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
