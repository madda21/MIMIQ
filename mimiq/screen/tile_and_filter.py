#!/usr/bin/env python3
"""tiles a proteome into 15-mers and scores every window with the processing model, writing scores.npy, protein_index.csv and top_peptides.csv."""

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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fasta",
                    help="a protein FASTA")
    ap.add_argument("model_pkl",
                    help="a pickle holding the fitted classifier with the flank width and "
                         "rich-feature flag it was trained with")
    ap.add_argument("outdir",
                    help="receives scores.npy, protein_index.csv and top_peptides.csv")
    ap.add_argument("--step", type=int, default=3,
                    help="tiling stride in residues (default 3)")
    ap.add_argument("--chunk-proteins", type=int, default=200,
                    help="proteins per worker task (default 200)")
    ap.add_argument("--workers", type=int, default=0,
                    help="worker processes, 0 for every core (default 0)")
    ap.add_argument("--benchmark", type=int, default=0,
                    help="score only this many proteins and report the rate")
    ap.add_argument("--global-top", type=int, default=2000000,
                    help="rows kept in top_peptides.csv (default 2000000)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    nw = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))
    threadpool_limits(1)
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
