#!/usr/bin/env python3
"""Compare PanQ against NetMHCIIpan 4.1/4.3 and MixMHC2pred, per study.

Reads the scored benchmark tables, computes per-study ROC-AUC for each predictor
and the paired sign and Wilcoxon tests across studies.

Writes per_study_with_43.csv and summary_all_studies.csv.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import binomtest, wilcoxon

OUT = "netmhc43_out"

# the 5 allotypes for which MixMHC2pred ships PWMs (benchmark_mixmhc2pred.py)
MATCHED5 = {
    "HLA-DQA1*01:02/DQB1*06:02",
    "HLA-DQA1*01:01/DQB1*05:01",
    "HLA-DQA1*05:01/DQB1*02:01",   # DQ2.5
    "HLA-DQA1*03:01/DQB1*03:02",   # DQ8
    "HLA-DQA1*01:02/DQB1*03:02",
}


def load_cache():
    """Merge the sharded worker caches. Keys are 'allele|length|offset', so
    shards split by allele merge without collision."""
    merged = {}
    for f in sorted(glob.glob(os.path.join(OUT, "cache43_w*.json"))
                    + glob.glob(os.path.join(OUT, "netmhciipan43_indep_cache.json"))):
        merged.update(json.load(open(f)))
    return merged


def best_rank(cache, peptides, alleles):
    """Best (minimum) EL percentile rank per peptide over the given allotypes."""
    best = {p: np.inf for p in peptides}
    for key, val in cache.items():
        if key.split("|")[0] not in alleles:
            continue
        for pep, v in val.items():
            if pep in best and v[0] < best[pep]:
                best[pep] = v[0]
    return pd.Series(best)


def per_study(d, models, min_n=30):
    rows = []
    for pmid, g in d[d.label == 1].groupby("pubmed_id"):
        prot = set(g.uniprot)
        sub = d[(d.pubmed_id == pmid) | ((d.label == 0) & (d.uniprot.isin(prot)))]
        sub = sub.dropna(subset=[c for _, c in models])
        y = sub.label.values
        if len(set(y)) < 2 or len(sub) < min_n:
            continue
        r = {"pubmed_id": int(pmid), "n": len(sub), "base": round(y.mean(), 3)}
        for name, col in models:
            r[name] = round(roc_auc_score(y, sub[col].values), 4)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def summarise(S, models, ours, tag):
    w = S.n / S.n.sum()
    print("\n" + "=" * 100)
    print(f"PER-STUDY ROC-AUC -- {tag}  ({len(S)} studies)")
    print("=" * 100)
    out = []
    for name, _ in models:
        row = {"model": name, "mean": round(S[name].mean(), 4),
               "median": round(S[name].median(), 4),
               "n_weighted": round((S[name] * w).sum(), 4)}
        if name != ours:
            wins = int((S[ours] > S[name]).sum())
            ties = int((S[ours] == S[name]).sum())
            nz = len(S) - ties
            row["ours_wins"] = f"{wins}/{len(S)}"
            row["sign_test_p"] = (round(binomtest(wins, nz, 0.5).pvalue, 5)
                                  if nz else np.nan)
            try:
                row["wilcoxon_p"] = round(
                    wilcoxon(S[ours], S[name]).pvalue, 5)
            except ValueError:
                row["wilcoxon_p"] = np.nan
            delta = (S[ours] - S[name]).values
            row["mean_delta"] = round(delta.mean(), 4)
            # bootstrap CI over studies -- studies are the sampling unit here
            rng = np.random.default_rng(0)
            bs = [rng.choice(delta, len(delta), replace=True).mean()
                  for _ in range(10000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row["delta_95CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
        out.append(row)
    T = pd.DataFrame(out)
    print(T.to_string(index=False))
    return T


def main():
    d = pd.read_csv("mix_out/three_way_scored.csv")
    d["peptide"] = d.peptide.astype(str).str.upper()
    print(f"independent set: {len(d):,} peptides "
          f"({int(d.label.sum()):,} positive) -- reused unchanged", file=sys.stderr)

    cache = load_cache()
    alleles43 = {k.split("|")[0] for k in cache}
    print(f"NetMHCIIpan-4.3 cache: {len(cache):,} batches, "
          f"{len(alleles43)} allotypes", file=sys.stderr)

    b8 = best_rank(cache, set(d.peptide), alleles43)
    b5 = best_rank(cache, set(d.peptide), MATCHED5 & alleles43)
    d["net43_8"] = -d.peptide.map(b8)          # negate: lower rank = better
    d["net43_5"] = -d.peptide.map(b5)
    d = d.replace([np.inf, -np.inf], np.nan)
    for c in ("net43_8", "net43_5"):
        print(f"  {c}: {d[c].notna().sum():,}/{len(d):,} scored", file=sys.stderr)

    MODELS = [("cnn9 (ours)", "cnn9_mean_logit"),
              ("MixMHC2pred (5)", "mix_score"),
              ("NetMHCIIpan-4.1 (8)", "net8"),
              ("NetMHCIIpan-4.1 (5, matched)", "net5"),
              ("NetMHCIIpan-4.3 (8)", "net43_8"),
              ("NetMHCIIpan-4.3 (5, matched)", "net43_5")]
    OURS = "cnn9 (ours)"

    S = per_study(d, MODELS)
    S.to_csv(os.path.join(OUT, "per_study_with_43.csv"), index=False)
    print("\nper-study table:")
    print(S.to_string(index=False))

    T = summarise(S, MODELS, OURS, "all studies >=30 peptides")
    T.to_csv(os.path.join(OUT, "summary_all_studies.csv"), index=False)

    S100 = S[S.n >= 100]
    T100 = summarise(S100, MODELS, OURS, "studies with >=100 peptides")
    T100.to_csv(os.path.join(OUT, "summary_studies_ge100.csv"), index=False)

    # 4.1 vs 4.3 directly, per study
    print("\n" + "=" * 100)
    print("DOES 4.3 BEAT 4.1 ON THIS SET?  (per-study, best-of-8)")
    print("=" * 100)
    w43 = int((S["NetMHCIIpan-4.3 (8)"] > S["NetMHCIIpan-4.1 (8)"]).sum())
    print(f"  4.3 higher than 4.1 in {w43}/{len(S)} studies, "
          f"sign test p={binomtest(w43, len(S), 0.5).pvalue:.4f}")
    print(f"  mean 4.1 {S['NetMHCIIpan-4.1 (8)'].mean():.4f} -> "
          f"4.3 {S['NetMHCIIpan-4.3 (8)'].mean():.4f} "
          f"(delta {S['NetMHCIIpan-4.3 (8)'].mean() - S['NetMHCIIpan-4.1 (8)'].mean():+.4f})")

    # pooled, reference only
    print("\n" + "=" * 100)
    print("POOLED -- distorted by study heterogeneity (Simpson's paradox), "
          "reference only")
    print("=" * 100)
    for tag, sub in (("all", d), ("15-mers", d[d.length == 15]),
                     ("naive to both", d[d.naive_to_both])):
        sub = sub.dropna(subset=[c for _, c in MODELS])
        if sub.label.nunique() < 2:
            continue
        y = sub.label.values
        line = f"  {tag:<16} n={len(sub):>6,} base={y.mean():.3f}  "
        line += "  ".join(f"{n}={roc_auc_score(y, sub[c].values):.4f}"
                          for n, c in MODELS)
        print(line)

    # agreement
    print("\n" + "=" * 100)
    print("AGREEMENT")
    print("=" * 100)
    dd = d.dropna(subset=[c for _, c in MODELS])
    for a, b in (("net8", "net43_8"), ("cnn9_mean_logit", "net43_8"),
                 ("cnn9_mean_logit", "net8"), ("mix_score", "net43_8")):
        r = np.corrcoef(dd[a].rank(), dd[b].rank())[0, 1]
        k = max(1, int(0.10 * len(dd)))
        ov = len(set(np.argsort(-dd[a].values)[:k])
                 & set(np.argsort(-dd[b].values)[:k])) / k
        print(f"  {a:<18} vs {b:<10} rank r={r:+.3f}  top-10% overlap {ov:.1%}")

    d.to_csv(os.path.join(OUT, "three_way_plus_43_scored.csv"), index=False)
    print("\n" + "-" * 100)
    print("CAVEAT (carried through unchanged): decoys came from OUR masking")
    print("procedure. Our model trained on it; no version of NetMHCIIpan and not")
    print("MixMHC2pred ever saw it. That favours us, so these numbers are")
    print("conservative for the external tools. Upgrading 4.1 -> 4.3 does not")
    print("address this confound.")
    print(f"\nwrote {OUT}/per_study_with_43.csv, summary_*.csv, "
          f"three_way_plus_43_scored.csv")


if __name__ == "__main__":
    main()
