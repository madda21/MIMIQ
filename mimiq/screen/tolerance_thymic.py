#!/usr/bin/env python3
r"""Partition the mimicked human proteins by thymic expression and tissue breadth.

Usage:
    mimiq tolerance-thymic HITS HPA CONSENSUS OUTDIR [--thymus-min X]

    --thymus-min X   nTPM at or above which a gene counts as thymus-expressed
                     (default 1.0)

Example:
    mimiq tolerance-thymic out/hits_with_human_dq.csv proteinatlas.tsv \
        rna_tissue_consensus.tsv out/thymic --thymus-min 1.0

HITS is a CSV needing human_uniprot, dq and human_dq. HPA and CONSENSUS are
Human Protein Atlas tab-separated downloads: HPA supplies the UniProt-to-
Ensembl map, and CONSENSUS needs Gene, Tissue and nTPM.

Writes into OUTDIR:
    candidate_thymic_status.csv  per protein: uniprot, ensembl, thymus_nTPM,
        max_nTPM, n_tissues_detected, thymus_expressed, ubiquitous,
        tissue_restricted, dangerous
    thymic_partition.csv         per set: set, n, pct_thymus_expressed,
        pct_ubiquitous, pct_tissue_restricted, pct_DANGEROUS, n_DANGEROUS

Three sets are compared: the both-presentable candidates, all mimicry hits,
and the whole proteome. The ubiquitous and tissue-restricted cuts are
fractions of the tissue count measured in CONSENSUS, not fixed numbers, so
re-pinning the atlas moves them. A protein absent from the atlas is dropped
rather than counted as not detected.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

DQ = 20.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hits"); ap.add_argument("hpa"); ap.add_argument("consensus")
    ap.add_argument("outdir"); ap.add_argument("--thymus-min", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    A = pd.read_csv(args.hpa, sep="\t", low_memory=False)
    A.columns = [c.strip('"') for c in A.columns]
    A["acc"] = A.Uniprot.fillna("").astype(str).str.split(",")
    A = A.explode("acc"); A["acc"] = A.acc.str.strip()
    U2E = A[A.acc != ""].drop_duplicates("acc").set_index("acc").Ensembl.to_dict()

    C = pd.read_csv(args.consensus, sep="\t", low_memory=False)
    C.columns = [c.strip() for c in C.columns]
    thy = C[C.Tissue.str.lower() == "thymus"].set_index("Gene").nTPM.to_dict()
    mx = C.groupby("Gene").nTPM.max().to_dict()
    ntis = C[C.nTPM >= 1].groupby("Gene").size().to_dict()
    ntot = C.Tissue.nunique()
    print(f"HPA consensus: {len(mx):,} genes across {ntot} tissues", file=sys.stderr)

    def classify(acc):
        e = U2E.get(acc)
        if e is None or e not in mx:
            return None
        t = thy.get(e, 0.0); m = mx.get(e, 0.0); k = ntis.get(e, 0)
        return {"ensembl": e, "thymus_nTPM": t, "max_nTPM": m,
                "n_tissues_detected": k,
                "thymus_expressed": t >= args.thymus_min,
                "ubiquitous": k >= 0.8 * ntot,
                "tissue_restricted": k <= 0.3 * ntot}

    H = pd.read_csv(args.hits)
    B = H[(H.dq >= DQ) & (H.human_dq >= DQ)].copy()
    tiers = {"candidates": sorted(set(B.human_uniprot.dropna())),
             "all_mimicry_hits": sorted(set(H.human_uniprot.dropna())),
             "whole_proteome": sorted(U2E)}
    rows = []
    for name, accs in tiers.items():
        recs = [classify(a) for a in accs]
        recs = [r for r in recs if r]
        D = pd.DataFrame(recs)
        if not len(D):
            continue
        dangerous = D.tissue_restricted & ~D.thymus_expressed
        rows.append({"set": name, "n": len(D),
                     "pct_thymus_expressed": 100 * D.thymus_expressed.mean(),
                     "pct_ubiquitous": 100 * D.ubiquitous.mean(),
                     "pct_tissue_restricted": 100 * D.tissue_restricted.mean(),
                     "pct_DANGEROUS": 100 * dangerous.mean(),
                     "n_DANGEROUS": int(dangerous.sum())})
        if name == "candidates":
            D["uniprot"] = [a for a in accs if classify(a)]
            D["dangerous"] = dangerous.values
            D.to_csv(os.path.join(args.outdir, "candidate_thymic_status.csv"),
                     index=False)
            DANG = D[D.dangerous]
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.outdir, "thymic_partition.csv"), index=False)
    print("\n" + "=" * 78, file=sys.stderr)
    print("THYMIC PARTITION OF THE MIMICKED HUMAN PROTEINS", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(R.round(1).to_string(index=False), file=sys.stderr)

    c = R[R.set == "candidates"].iloc[0]; w = R[R.set == "whole_proteome"].iloc[0]
    a = int(round(c.n_DANGEROUS)); b = int(c.n) - a
    cc = int(round(w.pct_DANGEROUS / 100 * w.n)); dd = int(w.n) - cc
    orr, p = fisher_exact([[a, b], [cc, dd]])
    print(f"\n  dangerous class (tissue-restricted AND thymus-negative):", file=sys.stderr)
    print(f"    candidates {c.pct_DANGEROUS:.1f}%  vs whole proteome "
          f"{w.pct_DANGEROUS:.1f}%   OR={orr:.2f}  p={p:.3g}", file=sys.stderr)
    print(f"    -> {a} of {int(c.n)} candidate look-alikes fall in the dangerous bin",
          file=sys.stderr)
    if a:
        cols = [x for x in ["uniprot","thymus_nTPM","max_nTPM","n_tissues_detected"]
                if x in DANG.columns]
        print("\n" + DANG.sort_values("max_nTPM", ascending=False)[cols]
              .head(15).to_string(index=False), file=sys.stderr)
    print(f"\nwrote {args.outdir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
