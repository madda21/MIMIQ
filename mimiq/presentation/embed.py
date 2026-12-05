#!/usr/bin/env python3
"""Precompute ESM-2 650M per-residue embeddings for the presentation model.

Writes one file per peptide batch, fp16, real residues only. Training reads these
rather than re-embedding, which is most of its runtime.

Usage:  mimiq embed-residues dataset_split.csv <residue_emb_dir>
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from .. import esm2

MAX_LEN = 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_csv")
    ap.add_argument("outdir")
    ap.add_argument("--esm-dir", default=None,
                    help="verified local ESM-2 snapshot directory (see "
                         "scripts/download_esm2.sh). Defaults to $MIMIQ_ESM2_DIR; "
                         "without either, the pinned revision is fetched from the hub.")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", file=sys.stderr)

    df = pd.read_csv(args.dataset_csv)
    peptides = list(dict.fromkeys(df["peptide"].astype(str).str.upper()))
    n = len(peptides)
    lengths = np.array([len(p) for p in peptides], dtype=np.int16)
    assert lengths.max() <= MAX_LEN, f"peptide longer than MAX_LEN: {lengths.max()}"
    print(f"{n} unique peptides, max length {lengths.max()}", file=sys.stderr)

    emb_path = os.path.join(args.outdir, "residue_embeddings.npy")
    arr = np.lib.format.open_memmap(emb_path, mode="w+",
                                    dtype=np.float16, shape=(n, MAX_LEN, 1280))

    # ESM-2 via the one pinned loader (mimiq/esm2.py): revision
    # 08e4846e537177426273712802403f7ba8261b6c, file digests verified.
    tok, esm = esm2.load(device=device, local_dir=args.esm_dir)

    t0 = time.time()
    for i in range(0, n, args.batch_size):
        batch = peptides[i:i + args.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = esm(input_ids=enc["input_ids"].to(device),
                      attention_mask=enc["attention_mask"].to(device))
            hidden = out.last_hidden_state          # (B, T, 1280)
        for j, seq in enumerate(batch):
            L = len(seq)
            # ESM-2: index 0 = CLS, 1..L = residues, L+1 = EOS. Take residues only.
            arr[i + j, :L] = hidden[j, 1:L + 1].cpu().numpy().astype(np.float16)

        if (i // args.batch_size) % 100 == 0 and i:
            done = i + len(batch)
            rate = done / (time.time() - t0)
            print(f"  {done}/{n} ({done/n:.1%})  {rate:.0f} pep/s  "
                  f"ETA {(n-done)/rate/60:.1f} min", file=sys.stderr)

    arr.flush()
    np.save(os.path.join(args.outdir, "residue_lengths.npy"), lengths)
    pd.DataFrame({"row_idx": np.arange(n), "peptide": peptides}).to_csv(
        os.path.join(args.outdir, "residue_index.csv"), index=False)

    gb = os.path.getsize(emb_path) / 1e9
    print(f"\nDone in {(time.time()-t0)/60:.1f} min -> {emb_path} ({gb:.1f} GB)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
