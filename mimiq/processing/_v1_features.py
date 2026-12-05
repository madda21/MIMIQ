#!/usr/bin/env python3
r"""The first-generation k-mer prefilter, kept so the improvement the deployed
featuriser gives can be measured against it.

Usage:
    python -m mimiq.processing._v1_features DATASET_CSV OUTDIR [options]

    --dq-sample N   DQ ligands sampled for the recall table (default 20000)
    --seed N        RNG seed (default 42)

Example:
    python -m mimiq.processing._v1_features \
        prefilter_out/prefilter_dataset.csv v1_out/

DATASET_CSV is build-processing-dataset's prefilter_dataset.csv and needs
peptide, label and split. The DQ ligand set is read from the data directory.

Writes into OUTDIR:
    prefilter_model.pkl   the selected model, its k-mer index, and the
                          held-out ROC-AUC and PR-AUC recorded alongside
    recall_by_locus.csv   top 1/5/10/25/50% recall for the held-out DR/DP
                          ligands and for DQ ligands the model never saw

Two feature sets are fitted, 2-mer and 2-mer+3-mer, and the wider one is kept
only if it gains more than 0.005 AUC. mimiq/processing/train.py holds the
deployed featuriser; this module is not a pipeline stage and has no mimiq
subcommand.
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

AAS = "ACDEFGHIKLMNPQRSTVWY"
VALID = set(AAS)
BASE = os.path.dirname(os.path.abspath(__file__))


def build_index(ks):
    idx, i = {}, 0
    for k in ks:
        combos = [""]
        for _ in range(k):
            combos = [c + a for c in combos for a in AAS]
        for t in combos:
            idx[t] = i
            i += 1
    return idx


def featurize(seqs, idx, ks):
    """CSR matrix of length-normalised k-mer counts."""
    indptr, indices, data = [0], [], []
    for s in seqs:
        counts = {}
        for k in ks:
            for i in range(len(s) - k + 1):
                j = idx.get(s[i:i + k])
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
        n = max(1, len(s))
        for j, c in counts.items():
            indices.append(j)
            data.append(c / n)
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.array(data, dtype=np.float32), np.array(indices), np.array(indptr)),
        shape=(len(seqs), len(idx)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_csv")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dq-sample", type=int, default=20000)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.dataset_csv)
    df["peptide"] = df.peptide.astype(str).str.upper()
    tr, te = df[df.split == "train"], df[df.split == "test"]
    print(f"train {len(tr):,} | test {len(te):,} | base rate {df.label.mean():.3f}",
          file=sys.stderr)

    results = {}
    for name, ks in [("2mer", (2,)), ("2mer+3mer", (2, 3))]:
        t0 = time.time()
        idx = build_index(ks)
        Xtr = featurize(tr.peptide.tolist(), idx, ks)
        Xte = featurize(te.peptide.tolist(), idx, ks)
        dens = Xtr.nnz / (Xtr.shape[0] * Xtr.shape[1])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Xtr, tr.label.values)
        p = clf.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(te.label.values, p)
        pr = average_precision_score(te.label.values, p)
        results[name] = {"auc": auc, "pr": pr, "clf": clf, "idx": idx, "ks": ks}
        print(f"  {name:<10} feats {len(idx):>5}  density {dens:.4%}  "
              f"ROC-AUC {auc:.4f}  PR-AUC {pr:.4f}  ({time.time()-t0:.0f}s)",
              file=sys.stderr)

    gain = results["2mer+3mer"]["auc"] - results["2mer"]["auc"]
    best = "2mer+3mer" if gain > 0.005 else "2mer"
    print(f"\n3-mers gain {gain:+.4f} AUC -> selected: {best}"
          f"  (2-mer kept unless the gain exceeds 0.005)", file=sys.stderr)
    B = results[best]

    with open(os.path.join(args.outdir, "prefilter_model.pkl"), "wb") as fh:
        pickle.dump({
            "clf": B["clf"], "kmer_index": B["idx"], "k_values": list(B["ks"]),
            "featurization": "CSR k-mer counts divided by peptide length; "
                             "use featurize() from train_prefilter.py",
            "heldout_roc_auc": B["auc"], "heldout_pr_auc": B["pr"],
            "trained_on": "SysteMHC v2 DR+DP eluted ligands, DQ peptides excluded",
            "negatives": "masked-region sampling, lengths matched to positives",
        }, fh)
    print(f"saved {args.outdir}/prefilter_model.pkl", file=sys.stderr)

    # recall by locus: the deciding measurement
    dqp = pd.read_csv(f"{BASE}/positives_unique.csv")
    dqp["peptide"] = dqp.peptide.astype(str).str.upper()
    dqp = dqp[dqp.peptide.str.len().between(13, 25)]
    dqp = dqp[dqp.peptide.map(lambda s: set(s) <= VALID)]
    dq = dqp.peptide.drop_duplicates()
    dq = dq.sample(n=min(args.dq_sample, len(dq)), random_state=args.seed).tolist()

    neg = te[te.label == 0].peptide.tolist()
    sneg = B["clf"].predict_proba(featurize(neg, B["idx"], B["ks"]))[:, 1]

    rows = []
    for nm, peps in [("DR/DP held-out", te[te.label == 1].peptide.tolist()),
                     ("DQ (never seen)", dq)]:
        sp = B["clf"].predict_proba(featurize(peps, B["idx"], B["ks"]))[:, 1]
        pool = np.concatenate([sp, sneg])
        row = {"ligands": nm, "n": len(peps)}
        for cut in (1, 5, 10, 25, 50):
            thr = np.percentile(pool, 100 - cut)
            row[f"top {cut}%"] = round(float((sp >= thr).mean()), 4)
        rows.append(row)
    R = pd.DataFrame(rows).set_index("ligands")
    R.to_csv(os.path.join(args.outdir, "recall_by_locus.csv"))

    print("\n" + "=" * 78, file=sys.stderr)
    print("RECALL BY LOCUS -- fraction of true ligands retained at each cut",
          file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(R.to_string(), file=sys.stderr)
    d1 = R.loc["DR/DP held-out", "top 1%"] - R.loc["DQ (never seen)", "top 1%"]
    d5 = R.loc["DR/DP held-out", "top 5%"] - R.loc["DQ (never seen)", "top 5%"]
    print(f"\n  DR/DP minus DQ:  top 1% {d1:+.4f}   top 5% {d5:+.4f}", file=sys.stderr)
    print("  Comparable across loci -> locus-pooling premise holds, cut aggressively.",
          file=sys.stderr)
    print("  DQ materially lower    -> filter is DR/DP-biased; use a gentler cut.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
