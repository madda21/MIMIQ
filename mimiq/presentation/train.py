#!/usr/bin/env python3
r"""Train the presentation model (Model 2) across seeds and report mean +/- SD.
Needs a GPU in practice, and precomputed residue embeddings.

Usage:
    mimiq train-presentation DATASET_CSV RESIDUE_DIR OUTPUT_DIR [options]

    --seeds N [N ...]   seeds to train (default 1 2 3 4 5)
    --prior F           nnPU class prior (default 0.08)
    --epochs N          maximum epochs per seed (default 60)
    --patience N        early-stopping patience in epochs (default 15)
    --batch-size N      peptides per step (default 256)
    --lr F              Adam learning rate (default 0.001)

Example:
    mimiq train-presentation dataset_split.csv residue_emb/ out/ \
        --seeds 1 2 3 4 5

DATASET_CSV is mimiq split's output; peptide, label and split are read.
RESIDUE_DIR holds the ESM-2 residue embeddings written by embed-residues.

Writes into OUTPUT_DIR:
    model_cnn9_seed<N>.pt  one per seed: state_dict, head, scaler, metrics
    seed_results.tsv       seed, lee_liu_val, test_auc_roc, test_auc_pr,
                           test_prec_top1pct, auc_roc_len15
    test_scores_seeds.npz  scores, labels, length

Embeddings load once and are shared across seeds, so RESIDUE_DIR must cover
every peptide in DATASET_CSV. Each checkpoint carries its own scaler.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score


from ..presentation.model import (          # noqa: E402
    Net, ResidueDataset, collate, make_mask, MAX_LEN)
from ..losses import NNPULoss, lee_liu


def evaluate(model, loader, device, mu_t, sd_t):
    model.eval()
    out, ys = [], []
    with torch.no_grad():
        for h, l, y in loader:
            h = (h.to(device, non_blocking=True).float() - mu_t) / sd_t
            out.append(model(h, make_mask(l, device)).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(out).astype(np.float64), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_csv")
    ap.add_argument("residue_dir")
    ap.add_argument("output_dir")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--prior", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", file=sys.stderr)

    ds = pd.read_csv(args.dataset_csv)
    ridx = pd.read_csv(os.path.join(args.residue_dir, "residue_index.csv"))
    lengths_all = np.load(os.path.join(args.residue_dir, "residue_lengths.npy"))
    t0 = time.time()
    X_all = np.load(os.path.join(args.residue_dir, "residue_embeddings.npy"))
    print(f"loaded {X_all.shape} {X_all.dtype} in {time.time()-t0:.0f}s", file=sys.stderr)

    ds["r"] = ds["peptide"].str.upper().map(dict(zip(ridx["peptide"], ridx["row_idx"])))
    assert ds["r"].isna().sum() == 0
    ds["r"] = ds["r"].astype(int)
    split = {s: ds[ds.split == s] for s in ("train", "val", "test")}
    rows = {s: split[s]["r"].values for s in split}
    y = {s: split[s]["label"].values.astype(np.float32) for s in split}
    plen_test = split["test"]["peptide"].str.len().values

    tr_rows = rows["train"]
    samp = tr_rows[np.random.default_rng(0).choice(
        len(tr_rows), size=min(20000, len(tr_rows)), replace=False)]
    buf = np.concatenate([X_all[r, :lengths_all[r]].astype(np.float32) for r in samp], axis=0)
    mu, sd = buf.mean(0), buf.std(0)
    sd[sd < 1e-6] = 1.0
    mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)

    loaders = {}
    for s in ("train", "val", "test"):
        d = ResidueDataset(X_all[rows[s]], lengths_all[rows[s]], y[s])
        if s == "train":
            w = np.where(y[s] == 1, 1.0 / y[s].sum(), 1.0 / (y[s] == 0).sum())
            loaders[s] = DataLoader(d, batch_size=args.batch_size, num_workers=4,
                                    pin_memory=True, collate_fn=collate,
                                    sampler=WeightedRandomSampler(w, len(w), replacement=True))
        else:
            loaders[s] = DataLoader(d, batch_size=1024, num_workers=4,
                                    pin_memory=True, collate_fn=collate)

    L15 = plen_test == 15
    results, test_scores = [], []

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", file=sys.stderr)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Net("cnn9").to(device)
        crit = NNPULoss(args.prior)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best, best_state, bad = -1.0, None, 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for h, l, yy in loaders["train"]:
                h = (h.to(device, non_blocking=True).float() - mu_t) / sd_t
                yy = yy.to(device)
                opt.zero_grad()
                crit(model(h, make_mask(l, device)), yy).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            vs, vy = evaluate(model, loaders["val"], device, mu_t, sd_t)
            ll = lee_liu(vs, vy)
            if ll > best:
                best, bad = ll, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"  early stop epoch {ep}", file=sys.stderr)
                    break
            if ep % 20 == 0:
                print(f"  ep{ep:3d} LL={ll:.4f} val_ROC={roc_auc_score(vy, vs):.4f}",
                      file=sys.stderr)

        model.load_state_dict(best_state)
        ts, ty = evaluate(model, loaders["test"], device, mu_t, sd_t)
        test_scores.append(ts)
        o = np.argsort(-ts)
        k = max(1, int(0.01 * len(ts)))
        r = {"seed": seed, "lee_liu_val": round(best, 4),
             "test_auc_roc": round(float(roc_auc_score(ty, ts)), 4),
             "test_auc_pr": round(float(average_precision_score(ty, ts)), 4),
             "test_prec_top1pct": round(float(ty[o[:k]].mean()), 4),
             "auc_roc_len15": round(float(roc_auc_score(ty[L15], ts[L15])), 4)}
        results.append(r)
        print("  " + json.dumps(r), file=sys.stderr)
        torch.save({"state_dict": best_state, "head": "cnn9", "mu": mu, "sd": sd,
                    "seed": seed, "metrics": r},
                   os.path.join(args.output_dir, f"model_cnn9_seed{seed}.pt"))

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output_dir, "seed_results.tsv"), sep="\t", index=False)

    # seed ensemble: mean rank across seeds
    ranks = np.mean([np.argsort(np.argsort(-s)) for s in test_scores], axis=0)
    ens = -ranks
    o = np.argsort(-ens)
    k = max(1, int(0.01 * len(ens)))
    ens_row = {"seed": "ENSEMBLE", "lee_liu_val": "-",
               "test_auc_roc": round(float(roc_auc_score(ty, ens)), 4),
               "test_auc_pr": round(float(average_precision_score(ty, ens)), 4),
               "test_prec_top1pct": round(float(ty[o[:k]].mean()), 4),
               "auc_roc_len15": round(float(roc_auc_score(ty[L15], ens[L15])), 4)}
    np.savez_compressed(os.path.join(args.output_dir, "test_scores_seeds.npz"),
                        scores=np.array(test_scores), labels=ty, length=plen_test)

    print("\n" + "=" * 86, file=sys.stderr)
    print("cnn9 SEED STABILITY", file=sys.stderr)
    print("=" * 86, file=sys.stderr)
    print(df.to_string(index=False), file=sys.stderr)
    num = df.drop(columns=["seed"])
    print("\nmean +/- SD across seeds:", file=sys.stderr)
    for c in num.columns:
        print(f"  {c:<20} {num[c].mean():.4f} +/- {num[c].std():.4f}", file=sys.stderr)
    print(f"\nseed rank-ensemble: {json.dumps(ens_row)}", file=sys.stderr)
    print(f"\n(NetMHCIIpan reference on the length-matched benchmark: ROC-AUC 0.9347)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
