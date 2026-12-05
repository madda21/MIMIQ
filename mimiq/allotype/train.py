#!/usr/bin/env python3
"""Train the allotype model: two branches, one objective, non-negative PU.

The peptide arm is Conv1d(1280->256, width 9) over frozen ESM-2 embeddings; the
groove arm mean-pools the 34-residue pseudosequence through an MLP. Gradients
flow through both arms and the shared head, never into ESM-2.

--fuse pre_pool (default) concatenates the groove per register and pools with
logsumexp. --seeds trains one model per seed. Writes a checkpoint, a test-split
scoring and a held-out scoring per seed.

This reproduces our published run and is not portable: it reads the
workspace the paper's runs were done in. The resulting weights are
already deposited under models/allotype.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


from .common import (CORE, DATA, DQ8_ALLELE, DQ25_ALLELE, EMB_DIM, EMB_MAXLEN, MODELS,
                     RESULTS, ROOT, log, md5str, require_stage, write_stage)


from ..losses import nnpu2

from ..paths import require_published_workspace

NREG = EMB_MAXLEN - CORE + 1          # 17 binding registers in a 25-mer
ALLOWED_SOURCES = {"observed", "generated", "other_allotype"}


class TwoBranch(nn.Module):
    def __init__(self, gin=EMB_DIM, gdim=64, nconv=256, hid=(256, 128), drop=0.3,
                 fuse="pre_pool"):
        super().__init__()
        self.fuse = fuse
        self.conv = nn.Conv1d(EMB_DIM, nconv, CORE)
        self.groove = nn.Sequential(nn.Linear(gin, 128), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(128, gdim), nn.ReLU())
        layers, prev = [], nconv + gdim
        for h in hid:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(drop)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x, regmask, g):
        h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)   # (B, NREG, nconv)
        gg = self.groove(g)                                            # (B, gdim)
        if self.fuse == "pre_pool":
            s = self.head(torch.cat([h, gg.unsqueeze(1).expand(-1, h.shape[1], -1)],
                                    -1)).squeeze(-1)                   # (B, NREG)
            return torch.logsumexp(s.masked_fill(~regmask, -1e4), dim=1)
        hp = h.masked_fill(~regmask.unsqueeze(-1), -1e4).max(1).values  # (B, nconv)
        return self.head(torch.cat([hp, gg], -1)).squeeze(-1)


def main():
    require_published_workspace(
        "mimiq train-allotype", DATA,
        "trains the allotype model reported in the paper")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["A", "B"])
    ap.add_argument("--defns", default="strict,groove")
    ap.add_argument("--seeds", default="20261006,20261007,20261008")
    ap.add_argument("--fuse", default="pre_pool", choices=["pre_pool", "post_pool"])
    ap.add_argument("--groove-enc", default="esm2mean",
                    choices=["esm2mean", "esm2mask_mean", "esm2flat"])
    ap.add_argument("--select", default="hard", choices=["hard", "pooled"])
    ap.add_argument("--pi-gen", type=float, default=0.05)
    ap.add_argument("--pi-oth", type=float, default=0.20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()

    require_stage("s1_assemble")
    require_stage("s2_embed")
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    PI = pd.read_csv(f"{DATA}/peptide_index.csv.gz")
    row_of = dict(zip(PI.peptide.astype(str), PI.row))
    E = np.load(f"{DATA}/emb.npy", mmap_mode="r")
    LN = np.load(f"{DATA}/lengths.npy")
    assert E.shape[1:] == (EMB_MAXLEN, EMB_DIM), E.shape
    log(f"embeddings {E.shape} | peptide index {len(PI):,}")

    gfile = {"esm2mean": "groove_esm2_mean.npy",
             "esm2mask_mean": "groove_esm2_mask_mean.npy",
             "esm2flat": "groove_esm2_flat.npy"}[a.groove_enc]
    GALL = np.load(f"{DATA}/{gfile}").astype(np.float32)
    gkeys_all = [l.strip() for l in open(f"{DATA}/groove_keys.txt") if l.strip()]
    assert len(gkeys_all) == len(GALL), (len(gkeys_all), GALL.shape)
    g_of = {k: i for i, k in enumerate(gkeys_all)}
    # SCALAR normalisation over EVERY groove, not per-dimension and not per-model.
    # Per-dimension z-scoring across only the two deployed grooves would map them to
    # +1/-1 in every dimension and throw away exactly the chemistry ESM-2 is here to
    # supply; one pair of scalars over every groove keeps groove arms comparable across
    # assemblies.
    gmu, gsd = float(GALL.mean()), float(GALL.std() + 1e-8)
    log(f"groove encoding {a.groove_enc} {GALL.shape} | scalar norm mu {gmu:.4f} sd {gsd:.4f}")

    PSF = f"{ROOT}/refdata/netmhciipan43/NetMHCIIpan_train/pseudosequence.2023.dat"
    PS = pd.read_csv(PSF, sep=r"\s+", header=None, names=["allele", "pseudo"])
    pmap = dict(zip(PS.allele.astype(str), PS.pseudo.astype(str)))
    P25, P8 = pmap[DQ25_ALLELE], pmap[DQ8_ALLELE]
    assert len(P25) == len(P8) == 34
    log(f"canonical grooves: DQ2.5 {P25} | DQ8 {P8}")

    HB = pd.read_csv(f"{DATA}/heldout_ba.csv")
    hold_peps = set(HB.peptide.astype(str))
    log(f"held-out BA peptides: {HB.peptide.nunique():,} distinct "
        f"({int(HB.is_nonbinder.astype(bool).sum()):,} non-binder rows)")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        log("WARNING: no CUDA device")
    REP = {"args": vars(a), "device": dev, "nnpu2_source": "scripts/train_allotype_v4.py",
           "groove_norm": {"mu": gmu, "sd": gsd, "scope": "all grooves in groove_keys.txt"},
           "runs": {}}

    for defn in a.defns.split(","):
        dpath = f"{DATA}/dataset_{a.model}_{defn}.csv.gz"
        T = pd.read_csv(dpath)
        T["source"] = T.source.astype(str)
        T["peptide"] = T.peptide.astype(str)

        # the no-verified-negatives guarantee, asserted
        bad_src = set(T.source.unique()) - ALLOWED_SOURCES
        if bad_src:
            sys.exit(f"FATAL: unexpected source values in {dpath}: {bad_src}")
        mism = int(((T.label == 1) != (T.source == "observed")).sum())
        if mism:
            sys.exit(f"FATAL: {mism} rows where label==1 disagrees with source=='observed'")
        leak = T.peptide.isin(hold_peps)
        if int(leak.sum()):
            sys.exit(f"FATAL: {int(leak.sum())} held-out BA peptides present in {dpath} -- "
                     f"the measured non-binders must never reach the loss")
        log(f"[{a.model}/{defn}] no-verified-negatives guard passed: sources "
            f"{sorted(T.source.unique())}, 0 held-out peptides present")

        T["row"] = T.peptide.map(row_of)
        n_unmapped = int(T.row.isna().sum())
        if n_unmapped:
            log(f"  WARNING dropping {n_unmapped:,} rows with no embedding (peptide > "
                f"{EMB_MAXLEN} aa or non-canonical)")
            T = T[T.row.notna()].copy()
        T["row"] = T.row.astype(int)
        T["len"] = T.peptide.str.len()
        n_short = int((T.len < CORE).sum())
        if n_short:
            log(f"  dropping {n_short:,} rows shorter than the {CORE}-mer core (no valid "
                f"register)")
            T = T[T.len >= CORE].copy()
        T["gidx"] = T.pseudo.astype(str).map(g_of)
        if T.gidx.isna().any():
            sys.exit("FATAL: a dataset pseudosequence is absent from groove_keys.txt")
        T["gidx"] = T.gidx.astype(int)
        assert T.groupby("peptide").split.nunique().max() == 1, "a peptide straddles the split"

        # The two canonical grooves are resolved from the pseudosequence FILE, not from
        # the dataset's representative-allele column, so the four-class scoring cannot be
        # silently misaddressed if that naming ever changes.
        if P25 not in set(T.pseudo.astype(str)) or P8 not in set(T.pseudo.astype(str)):
            sys.exit(f"FATAL: dataset {dpath} does not contain both canonical grooves")
        g25, g8 = g_of[P25], g_of[P8]

        tr = T[T.split == "train"].reset_index(drop=True)
        va = T[T.split == "val"].reset_index(drop=True)
        te = T[T.split == "test"].reset_index(drop=True)
        n_short_pos = int(((T.label == 1) & (T.len < 13)).sum())
        log(f"[{a.model}/{defn}] rows {len(T):,} | train {len(tr):,} val {len(va):,} "
            f"test {len(te):,} | grooves {T.gidx.nunique()} | positives "
            f"{int((T.label==1).sum()):,} | positives shorter than 13 aa {n_short_pos:,}")

        Gt = torch.from_numpy((GALL - gmu) / gsd).to(dev)

        # peptide standardisation from TRAINING rows only
        rs = np.random.default_rng(12345)
        samp = np.sort(rs.choice(tr.row.values, min(20000, len(tr)), replace=False))
        S = np.asarray(E[samp], dtype=np.float32)
        mu = torch.tensor(S.reshape(-1, EMB_DIM).mean(0), device=dev)
        sd = torch.tensor(S.reshape(-1, EMB_DIM).std(0) + 1e-6, device=dev)
        del S

        def tensors(rows, gidxs, labels=None):
            r = np.asarray(rows)
            o = np.argsort(r, kind="stable")
            x = np.asarray(E[r[o]], dtype=np.float32)[np.argsort(o, kind="stable")]
            x = (torch.from_numpy(x).to(dev) - mu) / sd
            ln = torch.from_numpy(LN[r].astype(np.int64)).to(dev)
            rm = torch.arange(NREG, device=dev)[None, :] <= (ln - CORE)[:, None]
            g = Gt[torch.from_numpy(np.asarray(gidxs)).to(dev)]
            y = (torch.from_numpy(np.asarray(labels, dtype=np.float32)).to(dev)
                 if labels is not None else None)
            return x, rm, g, y

        runs = {}
        for seed in [int(s) for s in a.seeds.split(",")]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = TwoBranch(gin=GALL.shape[1], fuse=a.fuse).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

            @torch.no_grad()
            def score(rows, gidxs, bs=2048):
                m.eval()
                out = []
                for i in range(0, len(rows), bs):
                    x, rm, g, _ = tensors(rows[i:i + bs], gidxs[i:i + bs])
                    out.append(m(x, rm, g).float().cpu().numpy())
                return np.concatenate(out) if out else np.zeros(0, np.float32)

            def val_auc(sub, sc):
                if a.select == "hard":
                    mk = ((sub.label == 1) | (sub.source == "other_allotype")).values
                    if mk.sum() > 10 and len(np.unique(sub.label.values[mk])) == 2:
                        return roc_auc_score(sub.label.values[mk], sc[mk]), "hard"
                return roc_auc_score(sub.label.values, sc), "pooled"

            best, bstate, bep = -1.0, None, -1
            hist = []
            for ep in range(a.epochs):
                m.train()
                perm = np.random.permutation(len(tr))
                tot, nb, nclamp = 0.0, 0, 0
                for i in range(0, len(perm), a.batch):
                    idx = perm[i:i + a.batch]
                    if len(idx) < 8:
                        continue
                    x, rm, g, y = tensors(tr.row.values[idx], tr.gidx.values[idx],
                                          tr.label.values[idx])
                    z = m(x, rm, g)
                    src = tr.source.values[idx]
                    isg = torch.from_numpy(src == "generated").to(dev)
                    iso = torch.from_numpy(src == "other_allotype").to(dev)
                    loss, cl = nnpu2(z[y == 1], z[isg], z[iso], a.pi_gen, a.pi_oth)
                    nclamp += int(cl)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                    opt.step()
                    tot += float(loss)
                    nb += 1
                sch.step()
                pv = score(va.row.values, va.gidx.values)
                auc, which = val_auc(va, pv)
                pooled = roc_auc_score(va.label.values, pv)
                hist.append({"epoch": ep + 1, "loss": tot / max(1, nb),
                             "val_auc": float(auc), "val_pooled": float(pooled),
                             "clamped_batches": nclamp})
                log(f"  [{a.model}/{defn}/s{seed}] ep {ep+1:>3} loss {tot/max(1,nb):+.4f} "
                    f"val[{which}] {auc:.4f} pooled {pooled:.4f} clamped {nclamp}")
                if auc > best:
                    best, bep = float(auc), ep + 1
                    bstate = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            if bstate is None:
                sys.exit("FATAL: no epoch produced a validation score")
            m.load_state_dict(bstate)

            ck = f"{MODELS}/{a.model}_{defn}_s{seed}.pt"
            torch.save({"state_dict": bstate, "mu": mu.cpu().numpy(), "sd": sd.cpu().numpy(),
                        "gkeys": gkeys_all, "gmu": gmu, "gsd": gsd, "fuse": a.fuse,
                        "groove_enc": a.groove_enc, "gin": int(GALL.shape[1]),
                        "pi_gen": a.pi_gen, "pi_oth": a.pi_oth, "seed": seed,
                        "best_val_auc": best, "best_epoch": bep}, ck)

            # test split, with the groove-scrambled control
            st = score(te.row.values, te.gidx.values)
            rng = np.random.default_rng(20261006)
            sc_g = te.gidx.values[rng.permutation(len(te))]
            ss = score(te.row.values, sc_g)
            te.assign(score=st, score_groove_scrambled=ss)[
                ["peptide", "allele", "pseudo_group", "canon_acc", "union_family",
                 "label", "source", "len", "score", "score_groove_scrambled"]
            ].to_csv(f"{RESULTS}/test_{a.model}_{defn}_s{seed}.csv.gz", index=False,
                     compression="gzip")

            def blk(mask, name):
                y = te.label.values[mask]
                if len(np.unique(y)) < 2 or mask.sum() < 20:
                    return None
                r = {"n": int(mask.sum()),
                     "auc": float(roc_auc_score(y, st[mask])),
                     "auc_groove_scrambled": float(roc_auc_score(y, ss[mask]))}
                r["drop"] = r["auc"] - r["auc_groove_scrambled"]
                log(f"    test {name:<30} n={r['n']:>7,} AUC {r['auc']:.4f} "
                    f"scrambled {r['auc_groove_scrambled']:.4f} drop {r['drop']:+.4f}")
                return r
            pos = te.label.values == 1
            tb = {"vs_other_allotype": blk(pos | (te.source.values == "other_allotype"),
                                           "vs OTHER-ALLOTYPE (hard)"),
                  "vs_generated": blk(pos | (te.source.values == "generated"),
                                      "vs GENERATED (easy)"),
                  "pooled": blk(np.ones(len(te), bool), "pooled")}

            # held-out BA, scored under BOTH grooves -> the two ABSOLUTE scores
            hp = sorted(p for p in hold_peps if p in row_of)
            hrows = np.array([row_of[p] for p in hp])
            n_hold_missing = len(hold_peps) - len(hp)
            s25 = score(hrows, np.full(len(hrows), g25))
            s8 = score(hrows, np.full(len(hrows), g8))
            pd.DataFrame({"peptide": hp, "score_DQ2.5": s25, "score_DQ8": s8}).to_csv(
                f"{RESULTS}/heldout_{a.model}_{defn}_s{seed}.csv.gz", index=False,
                compression="gzip")

            runs[str(seed)] = {"best_val_auc": best, "best_epoch": bep,
                               "test": tb, "history": hist,
                               "checkpoint": os.path.relpath(ck, ROOT),
                               "heldout_scored": len(hp),
                               "heldout_without_embedding": n_hold_missing}
            log(f"  [{a.model}/{defn}/s{seed}] DONE best val {best:.4f} @ epoch {bep}; "
                f"held-out scored {len(hp):,} (missing {n_hold_missing})")

        hv = [runs[s]["test"]["vs_other_allotype"]["auc"] for s in runs
              if runs[s]["test"]["vs_other_allotype"]]
        REP["runs"][defn] = {
            "dataset": os.path.relpath(dpath, ROOT),
            "rows": int(len(T)), "positives": int((T.label == 1).sum()),
            "grooves": int(T.gidx.nunique()),
            "positives_shorter_than_13aa": n_short_pos,
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
            "seeds": runs,
            "test_vs_other_allotype_mean": float(np.mean(hv)) if hv else None,
            "test_vs_other_allotype_sd": float(np.std(hv)) if hv else None,
        }
        if hv:
            log(f"[{a.model}/{defn}] test AUC vs other-allotype over {len(hv)} seeds: "
                f"{np.mean(hv):.4f} +/- {np.std(hv):.4f}")

    arte = []
    for defn in a.defns.split(","):
        for seed in [int(s) for s in a.seeds.split(",")]:
            arte += [f"{MODELS}/{a.model}_{defn}_s{seed}.pt",
                     f"{RESULTS}/test_{a.model}_{defn}_s{seed}.csv.gz",
                     f"{RESULTS}/heldout_{a.model}_{defn}_s{seed}.csv.gz"]
    rp = f"{RESULTS}/s3_train_{a.model}_report.json"
    with open(rp, "w") as fh:
        json.dump(REP, fh, indent=1, sort_keys=True, default=str)
    arte.append(rp)
    write_stage(f"s3_train_{a.model}", arte)
    print(f"S3_TRAIN_{a.model}_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
