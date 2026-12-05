#!/usr/bin/env python3
"""Score the independent benchmark with MixMHC2pred and compare it per study.
Needs a local MixMHC2pred installation.

Usage:
    mimiq bench-mixmhc2pred INDEP_DIR TOOLS_DIR OUTDIR [--length-stratum N]

    --length-stratum N   peptide length for the pooled secondary table
                         (default 15)

Writes into OUTDIR:
    peptides.txt             the input handed to the binary
    mixmhc2pred_raw.tsv      the binary's unmodified output
    three_way_scored.csv     scored.csv plus the MixMHC2pred column
    per_study_three_way.csv  pubmed_id, n, base, and one ROC-AUC column
                             per model

"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# 5 allotypes with MixMHC2pred PWMs, and their NetMHCIIpan cache names
MATCHED = {
    "DQA1_01_02__DQB1_06_02": "HLA-DQA1*01:02/DQB1*06:02",
    "DQA1_01_01__DQB1_05_01": "HLA-DQA1*01:01/DQB1*05:01",
    "DQA1_05_01__DQB1_02_01": "HLA-DQA1*05:01/DQB1*02:01",   # DQ2.5
    "DQA1_03_01__DQB1_03_02": "HLA-DQA1*03:01/DQB1*03:02",   # DQ8
    "DQA1_01_02__DQB1_03_02": "HLA-DQA1*01:02/DQB1*03:02",
}


def metrics(y, s):
    """s = higher is better."""
    return roc_auc_score(y, s), average_precision_score(y, s)


def netmhc_best(cache, peptides, alleles):
    """Best (minimum) percentile rank per peptide over the given allotypes."""
    best = {p: np.inf for p in peptides}
    for key, val in cache.items():
        al = key.split("|")[0]
        if al not in alleles:
            continue
        for pep, v in val.items():
            if pep in best and v[0] < best[pep]:
                best[pep] = v[0]
    return pd.Series(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("indep_dir")
    ap.add_argument("tools_dir")
    ap.add_argument("outdir")
    ap.add_argument("--length-stratum", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    d = pd.read_csv(os.path.join(args.indep_dir, "scored.csv"))
    print(f"independent set: {len(d):,} peptides ({int(d.label.sum()):,} positive)",
          file=sys.stderr)

    
    pep_file = os.path.abspath(os.path.join(args.outdir, "peptides.txt"))
    out_file = os.path.abspath(os.path.join(args.outdir, "mixmhc2pred_raw.tsv"))
    peps = d.peptide.astype(str).str.upper().unique()
    with open(pep_file, "w") as fh:
        fh.write("\n".join(peps) + "\n")
    if not os.path.exists(out_file):
        exe = os.path.join(args.tools_dir, "MixMHC2pred_unix")
        cmd = [exe, "--input", pep_file, "--output", out_file,
               "--alleles"] + list(MATCHED) + ["--no_context"]
        print(f"running MixMHC2pred on {len(peps):,} peptides...", file=sys.stderr)
        r = subprocess.run(cmd, cwd=args.tools_dir, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
            sys.exit("MixMHC2pred failed")
    M = pd.read_csv(out_file, sep="\t", comment="#")
    M = M.rename(columns={"Peptide": "peptide"})
    # lower %Rank = better, so negate to make "higher is better"
    d = d.merge(M[["peptide", "%Rank_best"]], on="peptide", how="left")
    d["mix_score"] = -d["%Rank_best"]
    print(f"  MixMHC2pred scored {d['%Rank_best'].notna().sum():,}", file=sys.stderr)

    # NetMHCIIpan, full 8 and matched 5
    cache = json.load(open(os.path.join(args.indep_dir, "netmhciipan_indep_cache.json")))
    all_alleles = {k.split("|")[0] for k in cache}
    b8 = netmhc_best(cache, set(d.peptide), all_alleles)
    b5 = netmhc_best(cache, set(d.peptide), set(MATCHED.values()))
    d["net8"] = -d.peptide.map(b8)
    d["net5"] = -d.peptide.map(b5)
    d = d.replace([np.inf, -np.inf], np.nan)
    print(f"  NetMHCIIpan allotypes: {len(all_alleles)} full, {len(MATCHED)} matched",
          file=sys.stderr)

    MODELS = [("cnn9 (ours)", "cnn9_mean_logit"),
              ("NetMHCIIpan (8 allotypes)", "net8"),
              ("NetMHCIIpan (5, matched)", "net5"),
              ("MixMHC2pred (5)", "mix_score")]


    rows = []
    for pmid, g in d[d.label == 1].groupby("pubmed_id"):
        prot = set(g.uniprot)
        sub = d[(d.pubmed_id == pmid) | ((d.label == 0) & (d.uniprot.isin(prot)))]
        sub = sub.dropna(subset=[c for _, c in MODELS])
        y = sub.label.values
        if len(set(y)) < 2 or len(sub) < 30:
            continue
        r = {"pubmed_id": int(pmid), "n": len(sub), "base": round(y.mean(), 3)}
        for name, col in MODELS:
            a, _ = metrics(y, sub[col].values)
            r[name] = round(a, 4)
        rows.append(r)
    S = pd.DataFrame(rows).sort_values("n", ascending=False)
    S.to_csv(os.path.join(args.outdir, "per_study_three_way.csv"), index=False)

    print("\n" + "=" * 96, file=sys.stderr)
    print("PER-STUDY ROC-AUC (primary comparison)", file=sys.stderr)
    print("=" * 96, file=sys.stderr)
    print(S.to_string(index=False), file=sys.stderr)

    print("\n  summary across studies:", file=sys.stderr)
    w = S.n / S.n.sum()
    for name, _ in MODELS:
        print(f"    {name:<28} mean {S[name].mean():.4f} | median {S[name].median():.4f} "
              f"| n-weighted {(S[name]*w).sum():.4f}", file=sys.stderr)

    ours = "cnn9 (ours)"
    print("\n  head-to-head (studies won by our model):", file=sys.stderr)
    for name, _ in MODELS:
        if name == ours:
            continue
        wins = int((S[ours] > S[name]).sum())
        print(f"    vs {name:<28} {wins}/{len(S)}", file=sys.stderr)

    L = d[(d.length == args.length_stratum)].dropna(subset=[c for _, c in MODELS])
    if len(L) and L.label.nunique() > 1:
        print(f"\n  {args.length_stratum}-mer stratum, pooled "
              f"(n={len(L):,}, {int(L.label.sum())} pos) -- reported for reference only; "
              f"pooling across studies is confounded (Section 10.2):", file=sys.stderr)
        for name, col in MODELS:
            a, p = metrics(L.label.values, L[col].values)
            print(f"    {name:<28} ROC {a:.4f} | PR {p:.4f}", file=sys.stderr)

    d.to_csv(os.path.join(args.outdir, "three_way_scored.csv"), index=False)
    print(f"\nwrote {args.outdir}/per_study_three_way.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
