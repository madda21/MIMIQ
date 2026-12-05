#!/usr/bin/env python3
r"""Measure the processing model's recall in the screening scenario: score every
window of held-out proteins and report what survives each cut depth.

Usage:
    mimiq eval-processing MODEL_PKL OUTDIR [options]

    --n-proteins N   held-out DQ source proteins to tile (default 300)
    --seed N         RNG seed for choosing them (default 42)

Example:
    mimiq eval-processing models/processing/prefilter_v3_model.pkl \
        eval_out/ --n-proteins 300

MODEL_PKL is a prefilter pickle holding clf, kmer_index, k_values and
heldout_roc_auc. The DQ ligand set, the sequence caches and the training
table all come from the data directory, not from arguments.

Writes OUTDIR/recall_screening_scenario.csv: cut, recall, enrichment and
windows_kept, one row per cut depth from top 0.5% to top 50%.

Proteins that appear in the training table are excluded, as are proteins
with no cached sequence or fewer than 60 residues, so the usable pool can be
smaller than --n-proteins asks for; the run reports both numbers.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd


from ._v1_features import featurize

BASE = os.path.dirname(os.path.abspath(__file__))
VALID = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 13, 25


def load_seqs():
    cache = {}
    for p in [f"{BASE}/prefilter_out/seq_cache.json", f"{BASE}/sequence_cache.json"]:
        if os.path.exists(p):
            cache.update(json.load(open(p)))
    # Optional extra sequence cache, named by the environment. The published
    # runs used a local pickle here; any pickle of {accession: sequence} works.
    p2 = os.environ.get("MIMIQ_SEQ_CACHE", "")
    if p2 and os.path.exists(p2):
        try:
            cache.update(pickle.load(open(p2, "rb")))
        except Exception:                                          # noqa: BLE001
            pass
    return {k: v for k, v in cache.items() if isinstance(v, str) and v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_pkl")
    ap.add_argument("outdir")
    ap.add_argument("--n-proteins", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    M = pickle.load(open(args.model_pkl, "rb"))
    clf, idx, ks = M["clf"], M["kmer_index"], tuple(M["k_values"])
    print(f"model: k={list(ks)}, {len(idx)} features, "
          f"held-out ROC-AUC {M['heldout_roc_auc']:.4f}", file=sys.stderr)

    seqs = load_seqs()
    trained_prots = set(pd.read_csv(f"{BASE}/prefilter_out/prefilter_dataset.csv",
                                    usecols=["uniprot_id"]).uniprot_id.astype(str))

    dq = pd.read_csv(f"{BASE}/positives_unique.csv")
    dq["peptide"] = dq.peptide.astype(str).str.upper()
    dq = dq[dq.peptide.str.len().between(MIN_LEN, MAX_LEN)]
    dq = dq[dq.peptide.map(lambda s: set(s) <= VALID)]
    dq["uniprot_id"] = dq.uniprot_id.astype(str)
    # proteins the prefilter never saw, that we have sequence for
    cand = [p for p in dq.uniprot_id.unique()
            if p not in trained_prots and p in seqs and len(seqs[p]) >= 60]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(cand)
    prots = cand[:args.n_proteins]
    print(f"DQ source proteins unseen by the prefilter: {len(cand):,} "
          f"-> using {len(prots)}", file=sys.stderr)

    lig_by_prot = dq.groupby("uniprot_id").peptide.apply(set).to_dict()

    all_scores, is_ligand, t0 = [], [], time.time()
    n_win = 0
    for i, acc in enumerate(prots):
        seq = seqs[acc]
        ligs = lig_by_prot.get(acc, set())
        wins, flags = [], []
        for L in range(MIN_LEN, MAX_LEN + 1):
            for s in range(len(seq) - L + 1):
                w = seq[s:s + L]
                if not set(w) <= VALID:
                    continue
                wins.append(w)
                flags.append(w in ligs)
        if not wins or not any(flags):
            continue
        sc = clf.predict_proba(featurize(wins, idx, ks))[:, 1]
        all_scores.append(sc)
        is_ligand.append(np.array(flags))
        n_win += len(wins)
        if i % 50 == 0 and i:
            print(f"  {i}/{len(prots)} proteins, {n_win:,} windows "
                  f"({time.time()-t0:.0f}s)", file=sys.stderr)

    # Pooled across proteins: one global ranking, as a real screen would do
    S = np.concatenate(all_scores)
    Y = np.concatenate(is_ligand)
    print(f"\ntiled {n_win:,} windows from {len(all_scores)} proteins; "
          f"{int(Y.sum()):,} are known DQ ligands "
          f"(base rate {Y.mean():.4%})", file=sys.stderr)

    rows = []
    for cut in (0.5, 1, 2, 5, 10, 25, 50):
        thr = np.percentile(S, 100 - cut)
        keep = S >= thr
        rec = float(Y[keep].sum() / Y.sum())
        rows.append({"cut": f"top {cut}%", "recall": round(rec, 4),
                     "enrichment": round(rec / (cut / 100), 2),
                     "windows_kept": int(keep.sum())})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.outdir, "recall_screening_scenario.csv"), index=False)

    print("\n" + "=" * 74, file=sys.stderr)
    print("PREFILTER RECALL IN THE SCREENING SCENARIO", file=sys.stderr)
    print("(fraction of known DQ ligands retained when keeping the top x% of all "
          "tiled windows)", file=sys.stderr)
    print("=" * 74, file=sys.stderr)
    print(R.to_string(index=False), file=sys.stderr)
    print("\n  enrichment = recall / cut; 1.0 means no better than taking a random x%",
          file=sys.stderr)
    r1 = R.loc[R.cut == "top 1%", "recall"].iloc[0]
    r5 = R.loc[R.cut == "top 5%", "recall"].iloc[0]
    print(f"\n  At top 1% you keep {r1:.1%} of true DQ ligands "
          f"(UHGP screen ≈ 3.6 GPU-hours).", file=sys.stderr)
    print(f"  At top 5% you keep {r5:.1%} "
          f"(≈ 18 GPU-hours).", file=sys.stderr)


if __name__ == "__main__":
    main()
