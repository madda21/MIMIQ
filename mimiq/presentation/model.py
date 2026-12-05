#!/usr/bin/env python3
r"""The pooling heads of the presentation model, and the ablation that chose one.

THIS FILE HAS TWO JOBS, AND BOTH ARE REAL.
  1. It is a LIBRARY. `CNN9Pool` and `Net` are imported by
     `presentation/train.py` and `presentation/score.py`, so the architecture
     that ships and the architecture that was ablated are the same code rather
     than two copies that could drift apart.
  2. It is a STAGE. Its `main()` fits every pooling head and writes
     `pooling_ablation.tsv`, the head-comparison table reported in Methods.
     Run it with `mimiq pooling-ablation`.
Neither job is incidental. Do not split them: the point of the ablation is that
it measures the code that ships, and the moment the two are separated that
guarantee is gone.

Usage:
    python -m mimiq.presentation.model DATASET_CSV RESIDUE_DIR OUTPUT_DIR
           [options]

    --heads H [H ...]   heads to fit (default mean max attention cnn9)
    --prior F           nnPU class prior (default 0.08)
    --epochs N          maximum epochs per head (default 100)
    --patience N        early-stopping patience in epochs (default 20)
    --batch-size N      peptides per step (default 256)
    --lr F              Adam learning rate (default 0.001)
    --seed N            RNG seed (default 42)

Example:
    python -m mimiq.presentation.model dataset_split.csv residue_emb/ \
        ablation_out/ --heads mean max attention cnn9

DATASET_CSV is mimiq split's output; peptide, label and split are read.
RESIDUE_DIR holds the embeddings written by embed-residues.

Writes into OUTPUT_DIR:
    model_pool_<head>.pt    one checkpoint per head
    test_scores_<head>.npz  that head's test scores
    pooling_ablation.tsv    the comparison table

CNN9Pool is the head that ships. Net puts it under an MLP of 512/256/128 to
one logit; the length mask keeps a short peptide from pooling over padding.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score

MAX_LEN = 25
DIM = 1280


# Data

class ResidueDataset(Dataset):
    """Returns RAW float16 residues. Standardisation happens on the GPU in the
    training loop -- doing it here would make each worker normalise a 25x1280
    array per sample in Python and starve the GPU."""

    def __init__(self, X, lengths, y):
        self.X, self.lengths, self.y = X, lengths, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), int(self.lengths[i]), float(self.y[i])


def collate(batch):
    hs, ls, ys = zip(*batch)
    return torch.stack(hs), torch.tensor(ls), torch.tensor(ys, dtype=torch.float32)


def make_mask(lengths, device):
    ar = torch.arange(MAX_LEN, device=device).unsqueeze(0)
    return ar < lengths.to(device).unsqueeze(1)          # (B, MAX_LEN) bool


# Pooling heads

class MeanPool(nn.Module):
    out_dim = DIM

    def forward(self, h, mask):
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1)


class MaxPool(nn.Module):
    out_dim = DIM

    def forward(self, h, mask):
        return h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values


class AttentionPool(nn.Module):
    out_dim = DIM

    def __init__(self, hidden=256):
        super().__init__()
        self.V = nn.Linear(DIM, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)

    def forward(self, h, mask):
        e = self.w(torch.tanh(self.V(h))).squeeze(-1)      # (B, L)
        e = e.masked_fill(~mask, float("-inf"))
        a = torch.softmax(e, dim=1).unsqueeze(-1)
        return (a * h).sum(1)


class CNN9Pool(nn.Module):
    """Conv over residues with a 9-wide kernel, then max over valid positions."""
    def __init__(self, channels=256, kernel=9):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(DIM, channels, kernel_size=kernel)
        self.out_dim = channels

    def forward(self, h, mask):
        lengths = mask.sum(1)                              # (B,)
        z = torch.relu(self.conv(h.transpose(1, 2)))       # (B, C, MAX_LEN-k+1)
        n_pos = z.shape[-1]
        # a window starting at p is valid iff p + kernel <= length
        pos = torch.arange(n_pos, device=h.device).unsqueeze(0)
        valid = (pos + self.kernel) <= lengths.unsqueeze(1)
        z = z.masked_fill(~valid.unsqueeze(1), -1e4)
        return z.max(dim=-1).values                        # (B, C)


HEADS = {"mean": MeanPool, "max": MaxPool, "attention": AttentionPool, "cnn9": CNN9Pool}


class Net(nn.Module):
    def __init__(self, head_name, hidden_dims=(512, 256, 128), dropout=0.5):
        super().__init__()
        self.pool = HEADS[head_name]() if head_name in ("attention", "cnn9") else HEADS[head_name]()
        layers, prev = [], self.pool.out_dim
        for hdim in hidden_dims:
            layers += [nn.Linear(prev, hdim), nn.BatchNorm1d(hdim), nn.ReLU(), nn.Dropout(dropout)]
            prev = hdim
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, h, mask):
        return self.mlp(self.pool(h, mask)).squeeze(-1)


# nnPU loss

class NNPULoss(nn.Module):
    def __init__(self, prior, beta=0.0, gamma=1.0):
        super().__init__()
        self.prior, self.beta, self.gamma = prior, beta, gamma

    def forward(self, logits, y):
        pos, unl = (y == 1).float(), (y == 0).float()
        n_pos = max(1.0, pos.sum().item())
        n_unl = max(1.0, unl.sum().item())
        lp, ln = torch.sigmoid(-logits), torch.sigmoid(logits)
        positive_risk = torch.sum(self.prior * pos / n_pos * lp)
        negative_risk = torch.sum((unl / n_unl - self.prior * pos / n_pos) * ln)
        if negative_risk.item() < -self.beta:
            return -self.gamma * negative_risk
        return positive_risk + negative_risk


def lee_liu(scores, labels, min_pred_frac=0.005):
    """Lee & Liu (2003) r^2 / P(predict positive), computed on LOGITS."""
    best = 0.0
    pos = labels == 1
    if pos.sum() == 0:
        return 0.0
    for t in np.quantile(scores, np.linspace(0.50, 0.999, 80)):
        pred = scores >= t
        pr = pred.mean()
        if pr < min_pred_frac:
            continue
        r = pred[pos].mean()
        best = max(best, float(r * r / pr))
    return best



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
    ap.add_argument("--prior", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heads", nargs="+", default=["mean", "max", "attention", "cnn9"])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", file=sys.stderr)

    ds = pd.read_csv(args.dataset_csv)
    ridx = pd.read_csv(os.path.join(args.residue_dir, "residue_index.csv"))
    lengths_all = np.load(os.path.join(args.residue_dir, "residue_lengths.npy"))
    print("Loading residue embeddings into RAM...", file=sys.stderr)
    t0 = time.time()
    X_all = np.load(os.path.join(args.residue_dir, "residue_embeddings.npy"))
    print(f"  {X_all.shape} {X_all.dtype} in {time.time()-t0:.0f}s "
          f"({X_all.nbytes/1e9:.1f} GB)", file=sys.stderr)

    ds["r"] = ds["peptide"].str.upper().map(dict(zip(ridx["peptide"], ridx["row_idx"])))
    assert ds["r"].isna().sum() == 0
    ds["r"] = ds["r"].astype(int)

    split = {s: ds[ds.split == s] for s in ("train", "val", "test")}
    rows = {s: split[s]["r"].values for s in split}
    y = {s: split[s]["label"].values.astype(np.float32) for s in split}
    plen = {s: split[s]["peptide"].str.len().values for s in split}

    # Per-dimension stats over REAL residues in train only.
    tr_rows = rows["train"]
    samp = tr_rows[np.random.default_rng(0).choice(len(tr_rows),
                                                   size=min(20000, len(tr_rows)), replace=False)]
    buf = []
    for r in samp:
        buf.append(X_all[r, :lengths_all[r]].astype(np.float32))
    buf = np.concatenate(buf, axis=0)
    mu, sd = buf.mean(0), buf.std(0)
    sd[sd < 1e-6] = 1.0
    print(f"Standardisation stats from {len(buf)} residues", file=sys.stderr)
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)

    loaders = {}
    for s in ("train", "val", "test"):
        d = ResidueDataset(X_all[rows[s]], lengths_all[rows[s]], y[s])
        if s == "train":
            w = np.where(y[s] == 1, 1.0 / y[s].sum(), 1.0 / (y[s] == 0).sum())
            loaders[s] = DataLoader(d, batch_size=args.batch_size, num_workers=4, pin_memory=True,
                                    sampler=WeightedRandomSampler(w, len(w), replacement=True),
                                    collate_fn=collate)
        else:
            loaders[s] = DataLoader(d, batch_size=1024, num_workers=4, pin_memory=True,
                                    collate_fn=collate)

    results = []
    for head in args.heads:
        print(f"\n=== head: {head} ===", file=sys.stderr)
        torch.manual_seed(args.seed)
        model = Net(head).to(device)
        crit = NNPULoss(args.prior)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"  parameters: {n_par/1e6:.2f}M", file=sys.stderr)

        best, best_state, bad = -1.0, None, 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for h, l, yy in loaders["train"]:
                h = (h.to(device, non_blocking=True).float() - mu_t) / sd_t
                yy = yy.to(device)
                opt.zero_grad()
                loss = crit(model(h, make_mask(l, device)), yy)
                loss.backward()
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
                    print(f"  early stop at epoch {ep}", file=sys.stderr)
                    break
            if ep % 10 == 0 or ep == 1:
                print(f"  ep{ep:4d}  LL={ll:.4f}  val_ROC={roc_auc_score(vy, vs):.4f}",
                      file=sys.stderr)

        model.load_state_dict(best_state)
        ts, ty = evaluate(model, loaders["test"], device, mu_t, sd_t)
        order = np.argsort(-ts)
        k = max(1, int(0.01 * len(ts)))
        base = ty.mean()
        L15 = plen["test"] == 15
        res = {
            "head": head, "params_M": round(n_par / 1e6, 2), "lee_liu_val": round(best, 4),
            "test_auc_roc": round(float(roc_auc_score(ty, ts)), 4),
            "test_auc_pr": round(float(average_precision_score(ty, ts)), 4),
            "test_prec_top1pct": round(float(ty[order[:k]].mean()), 4),
            "test_enrich_top1pct": round(float(ty[order[:k]].mean() / base), 2),
            "auc_roc_len15": round(float(roc_auc_score(ty[L15], ts[L15])), 4),
        }
        results.append(res)
        print("  " + json.dumps(res), file=sys.stderr)
        torch.save({"state_dict": best_state, "head": head, "mu": mu, "sd": sd,
                    "metrics": res},
                   os.path.join(args.output_dir, f"model_pool_{head}.pt"))
        np.savez_compressed(os.path.join(args.output_dir, f"test_scores_{head}.npz"),
                            logits=ts, labels=ty, length=plen["test"])

    tbl = pd.DataFrame(results).sort_values("auc_roc_len15", ascending=False)
    tbl.to_csv(os.path.join(args.output_dir, "pooling_ablation.tsv"), sep="\t", index=False)
    print("\n" + "=" * 96, file=sys.stderr)
    print("POOLING ABLATION  (auc_roc_len15 = length-matched, the screening-relevant number)",
          file=sys.stderr)
    print("=" * 96, file=sys.stderr)
    print(tbl.to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()
