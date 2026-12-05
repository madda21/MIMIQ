#!/usr/bin/env python3
"""Train the antigen-processing model (Model 1) and sweep four feature variants.
CPU only.

Usage:
    mimiq train-processing V1_DIR OUTDIR [options]

    --n-eval-proteins N   held-out proteins used for screening recall
                          (default 150)
    --seed N              RNG seed (default 42)

Example:
    mimiq train-processing prefilter_out/ prefilter_v3/ --n-eval-proteins 150

V1_DIR must contain prefilter_dataset.csv as written by
build-processing-dataset, with peptide, label, uniprot_id and split columns.
The DQ ligand set is read from the data directory, not from V1_DIR.

Writes OUTDIR/v3_sweep.csv: one row per variant with variant, n_feat, auc,
top1%, top5%, top10%, top25% and secs.

The four variants are a_mlp_long, b_gbm, c_rich_gbm and
d_rich_gbm_hardneg; c_rich_gbm is the one that ships, at flank 6 with the
rich featuriser. Variants are compared on screening recall in the top
percentiles rather than on AUC.

This stage writes the sweep table only. It does not write a model pickle, so
it will not regenerate models/processing/prefilter_v3_model.pkl.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AAS)}
PAD, NCAT = 20, 21
VALID = set(AAS)
MIN_LEN, MAX_LEN = 13, 25

# Kyte-Doolittle hydropathy, charge, volume (A^3), polarity -- scaled to ~[-1,1]
KD = dict(zip(AAS, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                    1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
CHG = dict(zip(AAS, [0, 0, -1, -1, 0, 0, .1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]))
VOL = dict(zip(AAS, [88, 108, 111, 138, 189, 60, 153, 166, 168, 166,
                     162, 114, 112, 143, 173, 89, 116, 140, 227, 193]))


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


def codes(seq, start, end, flank):
    out = []
    for off in range(-flank, 0):
        i = start + off
        out.append(AA_IDX.get(seq[i], PAD) if 0 <= i < len(seq) else PAD)
    for off in range(flank):
        i = start + off
        out.append(AA_IDX.get(seq[i], PAD) if i < len(seq) else PAD)
    for off in range(-flank, 0):
        i = end + off
        out.append(AA_IDX.get(seq[i], PAD) if 0 <= i < len(seq) else PAD)
    for off in range(flank):
        i = end + off
        out.append(AA_IDX.get(seq[i], PAD) if i < len(seq) else PAD)
    return out


def n_features(flank, rich):
    n = 4 * flank * NCAT + 1 + 20
    if rich:
        n += 2 * 400                     # P1-P1' joint, both termini
        n += 4 * flank * 3               # 3 physicochemical scales per position
    return n


def featurize(spans_by_prot, seqs, flank, rich):
    """spans_by_prot: list of (acc, [(start, end), ...]). Returns X, and the
    flat order of spans."""
    total = sum(len(v) for _, v in spans_by_prot)
    X = np.zeros((total, n_features(flank, rich)), dtype=np.float32)
    r = 0
    npos = 4 * flank
    onehot_end = npos * NCAT
    for acc, spans in spans_by_prot:
        seq = seqs[acc]
        for (s, e) in spans:
            cd = codes(seq, s, e, flank)
            for pos, c in enumerate(cd):
                X[r, pos * NCAT + c] = 1.0
            b = onehot_end
            X[r, b] = (e - s) / 25.0
            pep = seq[s:e]
            for a in pep:
                j = AA_IDX.get(a)
                if j is not None:
                    X[r, b + 1 + j] += 1.0
            X[r, b + 1: b + 21] /= max(1, len(pep))
            if rich:
                b2 = b + 21
                # P1-P1' joint at N-site (positions flank-1, flank) and C-site
                p1, p1p = cd[flank - 1], cd[flank]
                if p1 < 20 and p1p < 20:
                    X[r, b2 + p1 * 20 + p1p] = 1.0
                q1, q1p = cd[3 * flank - 1], cd[3 * flank]
                if q1 < 20 and q1p < 20:
                    X[r, b2 + 400 + q1 * 20 + q1p] = 1.0
                b3 = b2 + 800
                for pos, c in enumerate(cd):
                    if c < 20:
                        a = AAS[c]
                        X[r, b3 + pos * 3 + 0] = KD[a] / 4.5
                        X[r, b3 + pos * 3 + 1] = CHG[a]
                        X[r, b3 + pos * 3 + 2] = VOL[a] / 227.0
            r += 1
    return X


def dataset_matrix(df, seqs, flank, rich):
    """Build X for the training dataframe (peptide located by search)."""
    by_prot, order = [], []
    grouped = df.groupby("uniprot_id", sort=False)
    for acc, g in grouped:
        seq = seqs.get(acc, "")
        if not seq:
            continue
        spans = []
        for pep in g.peptide:
            i = seq.find(pep)
            if i < 0:
                continue
            spans.append((i, i + len(pep)))
            order.append(pep)
        if spans:
            by_prot.append((acc, spans))
    X = featurize(by_prot, seqs, flank, rich)
    return X, order


def screening_recall(predict_fn, seqs, prots, lig_by_prot, flank, rich, cuts):
    scores, flags = [], []
    for acc in prots:
        seq = seqs[acc]
        ligs = lig_by_prot.get(acc, set())
        spans, fl = [], []
        for L in range(MIN_LEN, MAX_LEN + 1):
            for s in range(len(seq) - L + 1):
                if not set(seq[s:s + L]) <= VALID:
                    continue
                spans.append((s, s + L))
                fl.append(seq[s:s + L] in ligs)
        if not spans or not any(fl):
            continue
        X = featurize([(acc, spans)], seqs, flank, rich)
        scores.append(predict_fn(X))
        flags.append(np.array(fl))
    S, Y = np.concatenate(scores), np.concatenate(flags)
    out = {}
    for c in cuts:
        thr = np.percentile(S, 100 - c)
        out[c] = float(Y[S >= thr].sum() / Y.sum())
    return out, int(Y.sum()), len(S)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("v1_dir")
    ap.add_argument("outdir")
    ap.add_argument("--n-eval-proteins", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    CUTS = [1, 5, 10, 25]

    seqs = load_seqs()
    df = pd.read_csv(os.path.join(args.v1_dir, "prefilter_dataset.csv"))
    df["peptide"] = df.peptide.astype(str).str.upper()
    df["uniprot_id"] = df.uniprot_id.astype(str)

    # evaluation proteins: DQ sources the prefilter never trained on
    trained = set(df.uniprot_id)
    dq = pd.read_csv(f"{BASE}/positives_unique.csv")
    dq["peptide"] = dq.peptide.astype(str).str.upper()
    dq = dq[dq.peptide.str.len().between(MIN_LEN, MAX_LEN)]
    dq = dq[dq.peptide.map(lambda s: set(s) <= VALID)]
    dq["uniprot_id"] = dq.uniprot_id.astype(str)
    cand = [p for p in dq.uniprot_id.unique()
            if p not in trained and p in seqs and len(seqs[p]) >= 60]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(cand)
    eval_prots = cand[:args.n_eval_proteins]
    lig_by_prot = dq.groupby("uniprot_id").peptide.apply(set).to_dict()
    print(f"eval on {len(eval_prots)} unseen proteins", file=sys.stderr)

    results = []

    def run(tag, flank, rich, make_model):
        t0 = time.time()
        X, order = dataset_matrix(df, seqs, flank, rich)
        lab = df.set_index("peptide").label.to_dict()
        spl = df.set_index("peptide").split.to_dict()
        y = np.array([lab[p] for p in order])
        sp = np.array([spl[p] for p in order])
        tr = sp == "train"
        m = make_model()
        m.fit(X[tr], y[tr])
        pf = (lambda A: m.predict_proba(A)[:, 1])
        auc = roc_auc_score(y[~tr], pf(X[~tr]))
        rec, npos, nwin = screening_recall(pf, seqs, eval_prots, lig_by_prot,
                                           flank, rich, CUTS)
        row = {"variant": tag, "n_feat": X.shape[1], "auc": round(auc, 4)}
        row.update({f"top{c}%": round(rec[c], 4) for c in CUTS})
        row["secs"] = int(time.time() - t0)
        results.append(row)
        print("  " + json.dumps(row), file=sys.stderr)
        return m, X, y, tr, order

    print("\n(a) v2 features, MLP to convergence", file=sys.stderr)
    run("a_mlp_long", 4, False, lambda: MLPClassifier(
        hidden_layer_sizes=(256, 64), alpha=1e-4, batch_size=512,
        learning_rate_init=1e-3, max_iter=200, early_stopping=True,
        n_iter_no_change=15, random_state=args.seed))

    print("\n(b) v2 features, gradient boosting", file=sys.stderr)
    run("b_gbm", 4, False, lambda: HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
        early_stopping=True, n_iter_no_change=20, random_state=args.seed))

    print("\n(c) richer features (flank 6 + P1-P1' joint + physchem), GBM",
          file=sys.stderr)
    mc, Xc, yc, trc, orderc = run("c_rich_gbm", 6, True,
                                  lambda: HistGradientBoostingClassifier(
                                      max_iter=400, learning_rate=0.1,
                                      max_leaf_nodes=63, early_stopping=True,
                                      n_iter_no_change=20, random_state=args.seed))

    print("\n(d) richer features + hard-negative mining", file=sys.stderr)
    s_tr = mc.predict_proba(Xc[trc])[:, 1]
    neg = yc[trc] == 0
    thr = np.percentile(s_tr[neg], 80)          # hardest 20% of negatives
    w = np.ones(trc.sum())
    w[neg & (s_tr >= thr)] = 4.0
    t0 = time.time()
    md = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1,
                                        max_leaf_nodes=63, early_stopping=True,
                                        n_iter_no_change=20, random_state=args.seed)
    md.fit(Xc[trc], yc[trc], sample_weight=w)
    pf = (lambda A: md.predict_proba(A)[:, 1])
    auc = roc_auc_score(yc[~trc], pf(Xc[~trc]))
    rec, npos, nwin = screening_recall(pf, seqs, eval_prots, lig_by_prot, 6, True, CUTS)
    row = {"variant": "d_rich_gbm_hardneg", "n_feat": Xc.shape[1], "auc": round(auc, 4)}
    row.update({f"top{c}%": round(rec[c], 4) for c in CUTS})
    row["secs"] = int(time.time() - t0)
    results.append(row)
    print("  " + json.dumps(row), file=sys.stderr)

    R = pd.DataFrame(results)
    R.to_csv(os.path.join(args.outdir, "v3_sweep.csv"), index=False)
    print("\n" + "=" * 92, file=sys.stderr)
    print(f"PREFILTER v3 SWEEP -- screening recall on {nwin:,} windows, "
          f"{npos} known DQ ligands", file=sys.stderr)
    print("=" * 92, file=sys.stderr)
    print(R.to_string(index=False), file=sys.stderr)
    print("\n  reference: v1 top1% 0.0340 | v2 top1% 0.0532", file=sys.stderr)
    best = R.sort_values("top1%", ascending=False).iloc[0]
    print(f"\n  best at top 1%: {best.variant} -> {best['top1%']:.4f} "
          f"({best['top1%']/0.0532:.2f}x v2)", file=sys.stderr)


if __name__ == "__main__":
    main()
