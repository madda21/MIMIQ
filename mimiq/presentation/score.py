#!/usr/bin/env python3
r"""Score peptides for HLA-DQ presentation with the 5-seed ensemble (Model 2).
Needs ESM-2 650M; uses the GPU if one is visible.

Usage:
    mimiq score-dq CANDIDATES_CSV SEED_MODEL_DIR OUTPUT_CSV [options]

    --esm-dir PATH    verified local ESM-2 snapshot, else $MIMIQ_ESM2_DIR,
                      else the pinned revision is fetched from the hub
    --batch-size N    peptides per forward pass (default 512)
    --limit N         score only the first N candidates (default 0, all)
    --reuse CSV       carry over logits for peptides already scored there

Example:
    mimiq score-dq out/windows.csv models/presentation out/dq_scored.csv \
        --batch-size 64

CANDIDATES_CSV needs a peptide column; every other column is carried through
to the output unchanged. SEED_MODEL_DIR is scanned for model_cnn9_seed*.pt,
and each checkpoint supplies its own scaler.

OUTPUT_CSV is the input's columns plus:
    dq_rank, dq_mean_logit, dq_logit_seed1..5, dq_ensemble_rank

sorted by dq_ensemble_rank. Rank on the logit columns, not on a sigmoid of
them, which saturates at 1.0 and ties the top of the list. With --reuse the
ranks are recomputed over the merged set, so they are not comparable with
the ranks in the reused file.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch


from ..presentation.model import Net, MAX_LEN
from .. import esm2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates_csv")
    ap.add_argument("seed_model_dir")
    ap.add_argument("output_csv")
    ap.add_argument("--esm-dir", default=None,
                    help="verified local ESM-2 snapshot directory (see "
                         "scripts/download_esm2.sh). Defaults to $MIMIQ_ESM2_DIR; "
                         "without either, the pinned revision is fetched from the hub.")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reuse", default="",
                    help="CSV of peptides already scored (e.g. a narrower cut). "
                         "Their logits are carried over instead of recomputed.")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}", file=sys.stderr)

    df = pd.read_csv(args.candidates_csv)
    if args.limit:
        df = df.head(args.limit)
    # score unique sequences once; map back afterwards
    peps = df.peptide.astype(str).str.upper().unique().tolist()
    plen = len(peps[0])
    print(f"{len(df):,} candidate windows -> {len(peps):,} unique {plen}-mers",
          file=sys.stderr)

    # A wider prefilter cut CONTAINS every peptide of a narrower one already
    # scored. Scoring is deterministic -- same weights, same input, same float32
    # path, eval mode -- so those logits are carried over rather than recomputed.
    # At a 5% cut this skips the 2.1M peptides of the 0.5% run (~0.9 GPU-hours).
    prior = None
    if args.reuse:
        prior = pd.read_csv(args.reuse)
        prior["peptide"] = prior.peptide.astype(str).str.upper()
        seed_cols = [c for c in prior.columns if c.startswith("dq_logit_seed")]
        prior = (prior[["peptide", "dq_mean_logit"] + seed_cols]
                 .drop_duplicates("peptide").reset_index(drop=True))
        have = set(prior.peptide)
        todo = [p for p in peps if p not in have]
        print(f"reuse: {len(peps)-len(todo):,} already scored | {len(todo):,} new "
              f"({len(todo)/673/3600:.1f} GPU-h, ~{128*len(todo)/673/3600:.0f} SBU)",
              file=sys.stderr)
        peps = todo

    ckpts = sorted(glob.glob(os.path.join(args.seed_model_dir, "model_cnn9_seed*.pt")))
    models = []
    for c in ckpts:
        # weights_only=False: the repo's own shipped checkpoint, not untrusted
        # input. torch 2.6 flipped this default to True.
        ck = torch.load(c, map_location="cpu", weights_only=False)
        m = Net(ck["head"]).to(dev)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append((m, torch.from_numpy(ck["mu"]).to(dev),
                       torch.from_numpy(ck["sd"]).to(dev)))
    print(f"ensemble members: {len(models)}", file=sys.stderr)

    # ESM-2 via the one pinned loader (mimiq/esm2.py): revision
    # 08e4846e537177426273712802403f7ba8261b6c, file digests verified.
    tok, esm = esm2.load(device=dev, local_dir=args.esm_dir)

    logits = np.zeros((len(models), len(peps)), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(peps), args.batch_size):
        batch = peps[i:i + args.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True)
        with torch.no_grad():
            hid = esm(input_ids=enc["input_ids"].to(dev),
                      attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
            res = hid[:, 1:plen + 1, :]                 # real residues only
            B = res.shape[0]
            pad = torch.zeros(B, MAX_LEN, res.shape[-1], device=dev, dtype=res.dtype)
            pad[:, :plen] = res
            mask = torch.zeros(B, MAX_LEN, dtype=torch.bool, device=dev)
            mask[:, :plen] = True
            for k, (m, mu, sd) in enumerate(models):
                logits[k, i:i + B] = m((pad - mu) / sd, mask).cpu().numpy()
        if (i // args.batch_size) % 200 == 0 and i:
            done = i + B
            r = done / (time.time() - t0)
            print(f"  {done:,}/{len(peps):,} ({done/len(peps):.1%})  {r:,.0f} pep/s  "
                  f"ETA {(len(peps)-done)/r/60:.0f} min", file=sys.stderr)

    print(f"scored in {(time.time()-t0)/60:.1f} min", file=sys.stderr)

    S = pd.DataFrame({"peptide": peps, "dq_mean_logit": logits.mean(axis=0)})
    for k in range(len(models)):
        S[f"dq_logit_seed{k+1}"] = logits[k]
    if prior is not None:
        S = pd.concat([prior, S], ignore_index=True)

    # Ranks are computed AFTER merging the reused and new scores, so they are
    # ranks over the full candidate set. Ranking each part separately and
    # concatenating would produce two interleaved rank scales.
    seed_cols = [c for c in S.columns if c.startswith("dq_logit_seed")]
    S["dq_ensemble_rank"] = np.mean(
        [np.argsort(np.argsort(-S[c].values)) for c in seed_cols], axis=0)
    out = df.merge(S, on="peptide", how="left")
    out = out.sort_values("dq_ensemble_rank").reset_index(drop=True)
    out.insert(0, "dq_rank", np.arange(1, len(out) + 1))
    out.to_csv(args.output_csv, index=False)

    print(f"\nwrote {args.output_csv}", file=sys.stderr)
    q = np.percentile(out.dq_mean_logit, [50, 90, 99, 99.9])
    print(f"DQ logit distribution: median {q[0]:.2f} | p90 {q[1]:.2f} | "
          f"p99 {q[2]:.2f} | p99.9 {q[3]:.2f}", file=sys.stderr)
    # Only report provenance columns the input carried. A shard file is
    # a bare peptide list, and an unconditional column selection here raised a
    # KeyError AFTER the results were already on disk -- costing nothing but
    # marking eight completed GPU jobs as FAILED, which is the kind of thing
    # that gets a good run thrown away by mistake.
    print("\ntop 10 candidates:", file=sys.stderr)
    cols = [c for c in ["dq_rank", "peptide", "protein_id", "start",
                        "prefilter_score", "dq_mean_logit"] if c in out.columns]
    print(out.head(10)[cols].to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()
