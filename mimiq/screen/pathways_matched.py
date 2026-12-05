#!/usr/bin/env python3
"""tests pathway enrichment over the both-presentable targets against all matched proteins, writing a pathway_enrichment.csv of its own, not the one deposited at Zenodo."""
import argparse
import collections
import os
import sys

import numpy as np
import pandas as pd

from .annotate import fetch_annotations, hypergeom_sf

MIN_BG = 5
MIN_FG = 3


def enrichment(ann, fg, bg):
    def terms(accs):
        d = collections.defaultdict(set)
        for a in accs:
            v = ann.get(a, {})
            for gid, gname in v.get("go", []):
                d[f"{gid}|{gname}"].add(a)
            for k in v.get("keywords", []):
                d[f"KW|{k}"].add(a)
        return d

    tb, tf = terms(bg), terms(fg)
    M, Nn = len(bg), len([a for a in fg if a in ann])
    rows = []
    for t, s in tf.items():
        n = len(tb.get(t, ()))
        k = len(s)
        if n < MIN_BG or k < MIN_FG:
            continue
        rows.append({"term": t, "k": k, "n_bg": n,
                     "expected": round(Nn * n / M, 2),
                     "fold": round((k / Nn) / (n / M), 2),
                     "p": hypergeom_sf(k, M, n, Nn),
                     "genes": ",".join(sorted(ann[a].get("gene") or a for a in s))})
    E = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    if len(E):
        m_ = len(E)
        q = E.p.values * m_ / (np.arange(m_) + 1)
        E["q"] = np.minimum(1.0, np.minimum.accumulate(q[::-1])[::-1])
    return E, M, Nn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hits_csv",
                    help="stage-7 output with columns human_uniprot, dq and human_dq")
    ap.add_argument("outdir",
                    help="receives pathway_enrichment.csv and uniprot_annotations_cache.json")
    ap.add_argument("--threshold", type=float, default=20.0,
                    help="both-sides presentability gate on dq and human_dq")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    H = pd.read_csv(args.hits_csv)
    for c in ("human_uniprot", "dq", "human_dq"):
        if c not in H.columns:
            sys.exit(f"FATAL: {args.hits_csv} has no column {c!r}")
    T = args.threshold

    fg = sorted(set(H[(H.dq >= T) & (H.human_dq >= T)].human_uniprot))
    bg = sorted(set(H.human_uniprot))
    print(f"  foreground: {len(fg):,} both-presentable human proteins",
          file=sys.stderr)
    print(f"annotating {len(bg):,} matched human proteins...", file=sys.stderr)
    ann = fetch_annotations(
        bg, cache_path=os.path.join(args.outdir, "uniprot_annotations_cache.json"))

    E, M, Nn = enrichment(ann, fg, bg)
    out = os.path.join(args.outdir, "pathway_enrichment.csv")
    E.to_csv(out, index=False)

    print("\n" + "=" * 88, file=sys.stderr)
    print(f"PATHWAY ENRICHMENT -- {Nn} both-presentable proteins vs {M} matched "
          f"proteins", file=sys.stderr)
    print("(background = human proteins matched by ANY candidate, so conservation "
          "is held roughly fixed)", file=sys.stderr)
    print("=" * 88, file=sys.stderr)
    sig = E[E.q < 0.05] if len(E) else E
    if len(sig):
        for _, r in sig.head(25).iterrows():
            print(f"  {r.term[:60]:<60} {r.k:>3}/{r.n_bg:<5} fold {r.fold:>5.1f} "
                  f"q={r.q:.2e}", file=sys.stderr)
    else:
        print("  NOTHING passes FDR 0.05.", file=sys.stderr)
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
