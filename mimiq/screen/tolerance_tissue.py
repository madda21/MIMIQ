#!/usr/bin/env python3
r"""Classify the mimicked human proteins by tissue specificity and shortlist the
candidates whose human look-alike is tissue-restricted.

Usage:
    mimiq tolerance-tissue HITS HPA OUTDIR [--threshold X]

    --threshold X   mean-logit gate applied to both sides (default 20.0)

Example:
    mimiq tolerance-tissue out/hits_with_human_dq.csv proteinatlas.tsv \
        out/tissue --threshold 20

HITS is a CSV needing human_uniprot, peptide, dq, human_dq and peptide_lean.
HPA is the Human Protein Atlas proteinatlas.tsv download, read by column name:
Uniprot, Gene, Gene description, RNA tissue specificity, RNA tissue specific
nTPM, Protein class, Disease involvement, Subcellular main location and
Secretome location. A missing column is filled with an empty string.

Writes into OUTDIR:
    specificity_composition.csv   set, n, and the percentage in each HPA
        specificity class
    organ_enrichment.csv          foreground, background, term, k, n_bg,
        expected, fold, p, q_bh
    both_presentable_annotated.csv  the gated hits with the HPA columns added
    organ_shortlist.csv           the tissue-restricted subset of those, in a
        disease-relevant organ, sorted by organ then dq

The specificity classes are HPA's own categorical columns, not recomputed here.
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

DQ_TIER = 20.0
# organs where a DQ-restricted response is mechanistically interesting.
# celiac -> small intestine; T1D -> pancreas; plus the rest of the gut tract
# the microbiome contacts, and thyroid as the third DQ-linked axis.
FOCUS = {
    "small intestine": "celiac (DQ2.5)", "duodenum": "celiac (DQ2.5)",
    "intestine": "celiac (DQ2.5)",
    "pancreas": "type 1 diabetes (DQ8)",
    "colon": "gut", "rectum": "gut", "stomach": "gut", "appendix": "gut",
    "salivary gland": "gut", "esophagus": "gut", "liver": "gut-adjacent",
    "thyroid gland": "autoimmune thyroid", "thyroid": "autoimmune thyroid",
}


def enrich(fg, bg, key):
    """Hypergeometric, with fg required to be a SUBSET of bg."""
    bg = set(bg) | set(fg)
    M, N = len(bg), len(fg)
    rows = []
    for term, members in key.items():
        mm = members & bg
        k = len(members & set(fg))
        if len(mm) < 3 or k < 1:
            continue
        exp = N * len(mm) / M
        rows.append({"term": term, "k": k, "n_bg": len(mm), "expected": exp,
                     "fold": k / exp if exp else np.nan,
                     "p": hypergeom.sf(k - 1, M, len(mm), N)})
    R = pd.DataFrame(rows)
    if len(R):
        R = R.sort_values("p")
        R["q_bh"] = np.minimum(1, R.p * len(R) / np.arange(1, len(R) + 1))
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hits")
    ap.add_argument("hpa")
    ap.add_argument("outdir")
    ap.add_argument("--threshold", type=float, default=DQ_TIER)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    T = args.threshold

    H = pd.read_csv(args.hits)
    print(f"{len(H):,} mimicry hits | {H.human_uniprot.nunique():,} human proteins",
          file=sys.stderr)

    A = pd.read_csv(args.hpa, sep="\t", low_memory=False)
    A.columns = [c.strip('"') for c in A.columns]
    # HPA lists several accessions per gene; explode so any of them can join
    A["acc"] = A.Uniprot.fillna("").astype(str).str.split(",")
    A = A.explode("acc")
    A["acc"] = A.acc.str.strip()
    A = A[A.acc != ""]
    G = A.drop_duplicates("acc").set_index("acc")
    print(f"HPA: {A.Gene.nunique():,} genes | {len(G):,} accessions", file=sys.stderr)

    # tiers
    raw = set(H.human_uniprot.dropna())
    hum = set(H[H.human_dq >= T].human_uniprot.dropna())
    both = set(H[(H.dq >= T) & (H.human_dq >= T)].human_uniprot.dropna())
    dq25 = set(H[(H.dq >= T) & (H.human_dq >= T)
                 & (H.peptide_lean == "DQ2.5")].human_uniprot.dropna())
    dq8 = set(H[(H.dq >= T) & (H.human_dq >= T)
                & (H.peptide_lean == "DQ8")].human_uniprot.dropna())
    tiers = {"raw_hits": raw, "human_presentable": hum, "both_presentable": both,
             "both_DQ2.5lean": dq25, "both_DQ8lean": dq8}
    for k, v in tiers.items():
        print(f"  {k:<20} {len(v):>6,} proteins | "
              f"{len(v & set(G.index)):>6,} in HPA", file=sys.stderr)

    # specificity category composition
    spec = G["RNA tissue specificity"].fillna("unknown")
    print("\n" + "=" * 78, file=sys.stderr)
    print("RNA TISSUE SPECIFICITY COMPOSITION", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    comp = []
    allp = set(G.index)
    for name, s in [("whole_proteome", allp)] + list(tiers.items()):
        v = spec[list(s & allp)].value_counts(normalize=True)
        comp.append({"set": name, "n": len(s & allp),
                     **{k: round(100 * v.get(k, 0), 1) for k in
                        ("Tissue enriched", "Group enriched", "Tissue enhanced",
                         "Low tissue specificity", "Not detected")}})
    C = pd.DataFrame(comp)
    print(C.to_string(index=False), file=sys.stderr)
    C.to_csv(os.path.join(args.outdir, "specificity_composition.csv"), index=False)

    # which organs, vs both backgrounds
    def organ_key(universe):
        """term -> set(accessions enriched/enhanced in that tissue)."""
        key = {}
        sub = G.loc[list(universe & allp)]
        for acc, txt in sub["RNA tissue specific nTPM"].fillna("").items():
            for t in re.split(r"[;,]", str(txt)):
                t = t.split(":")[0].strip().lower()
                if t:
                    key.setdefault(t, set()).add(acc)
        return key

    results = {}
    for fg_name, fg in tiers.items():
        for bg_name, bg in [("whole_proteome", allp), ("raw_hits", raw & allp)]:
            if fg_name == "raw_hits" and bg_name == "raw_hits":
                continue
            key = organ_key(set(bg) | set(fg))
            R = enrich(fg & allp, bg, key)
            if len(R):
                R.insert(0, "background", bg_name)
                R.insert(0, "foreground", fg_name)
                results[(fg_name, bg_name)] = R
    if results:
        ALL = pd.concat(results.values(), ignore_index=True)
        ALL.to_csv(os.path.join(args.outdir, "organ_enrichment.csv"), index=False)
        print("\n" + "=" * 78, file=sys.stderr)
        print("ORGAN ENRICHMENT (top hits, q<0.25)", file=sys.stderr)
        print("=" * 78, file=sys.stderr)
        sig = ALL[ALL.q_bh < 0.25].sort_values("p")
        if len(sig):
            print(sig.head(25).to_string(index=False), file=sys.stderr)
        else:
            print("  nothing survives multiple testing -- as predicted, the "
                  "matched\n  proteins are conservation-driven and mostly "
                  "ubiquitously expressed.", file=sys.stderr)

    # THE DELIVERABLE: organ-relevant shortlist
    print("\n" + "=" * 78, file=sys.stderr)
    print("SHORTLIST: candidates whose human look-alike is tissue-restricted",
          file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    B = H[(H.dq >= T) & (H.human_dq >= T)].copy()
    for c, src in [("gene", "Gene"), ("description", "Gene description"),
                   ("tissue_spec", "RNA tissue specificity"),
                   ("tissue", "RNA tissue specific nTPM"),
                   ("protein_class", "Protein class"),
                   ("disease", "Disease involvement"),
                   ("subcell", "Subcellular main location"),
                   ("secretome", "Secretome location")]:
        B[c] = B.human_uniprot.map(G[src]) if src in G.columns else ""

    def focus_of(t):
        tl = str(t).lower()
        hits = {v for k, v in FOCUS.items() if k in tl}
        return ";".join(sorted(hits))

    B["focus_organ"] = B.tissue.map(focus_of)
    B["restricted"] = B.tissue_spec.isin(
        ["Tissue enriched", "Group enriched", "Tissue enhanced"])
    B.to_csv(os.path.join(args.outdir, "both_presentable_annotated.csv"), index=False)

    S = B[B.restricted & (B.focus_organ != "")].copy()
    S = S.sort_values(["focus_organ", "dq"], ascending=[True, False])
    S.to_csv(os.path.join(args.outdir, "organ_shortlist.csv"), index=False)
    print(f"  {len(B):,} both-presentable pairs | "
          f"{int(B.restricted.sum()):,} tissue-restricted | "
          f"{len(S):,} in a disease-relevant organ\n", file=sys.stderr)
    if len(S):
        cols = ["peptide", "dq", "human_uniprot", "gene", "focus_organ",
                "tissue_spec", "peptide_lean", "n_strains"]
        cols = [c for c in cols if c in S.columns]
        print(S[cols].head(40).to_string(index=False), file=sys.stderr)
        print(f"\n  by organ:", file=sys.stderr)
        for k, n in S.focus_organ.value_counts().items():
            print(f"    {k:<26} {n:>4} peptide pairs, "
                  f"{S[S.focus_organ==k].human_uniprot.nunique()} proteins",
                  file=sys.stderr)
    print(f"\nwrote {args.outdir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
