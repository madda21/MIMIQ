#!/usr/bin/env python3
r"""Assemble the processing model's training table and fit the first-generation
prefilter on it. CPU, with network access for missing sequences.

Usage:
    mimiq build-processing-dataset DRDP_CSV OUTDIR [options]

    --neg-per-protein N   negatives sampled per positive protein (default 10)
    --max-fetch N         cap on UniProt sequence requests (default 6000)
    --seed N              RNG seed (default 42)

Example:
    mimiq build-processing-dataset drdp_ligands.csv prefilter_out/ \
        --neg-per-protein 10

DRDP_CSV is the HLA-DR and HLA-DP eluted-ligand table and needs peptide,
uniprot_id and locus. Sequences come from the data directory's caches, then
from the UniProt REST API, so a run on a fresh machine needs network.

Writes into OUTDIR:
    prefilter_dataset.csv  peptide, uniprot_id, locus, label, L, split
    seq_cache.json         sequences fetched this run, reused on rerun
    prefilter_model.pkl    the fitted v1 model and its k-mer index
    recall_by_locus.csv    top 1/5/10/25% recall, one row per ligand set

Negatives are drawn from masked regions of the positives' own proteins and
length-matched to them, so label is not separable on length alone. DQ ligands
are removed from the positives. The split is grouped by protein, so no
protein appears on both sides of it.
"""

import argparse
import collections
import json
import os
import pickle
import random
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

UA = "Mozilla/5.0 (academic research)"
AAS = "ACDEFGHIKLMNPQRSTVWY"
VALID = set(AAS)
MIN_LEN, MAX_LEN, FLANK = 13, 25, 2


# sequences
def load_caches(base):
    cache = {}
    p1 = os.path.join(base, "sequence_cache.json")
    if os.path.exists(p1):
        cache.update(json.load(open(p1)))
    # Optional extra sequence cache, named by the environment. The published
    # runs used a local pickle here; any pickle of {accession: sequence} works.
    p2 = os.environ.get("MIMIQ_SEQ_CACHE", "")
    if p2 and os.path.exists(p2):
        try:
            cache.update(pickle.load(open(p2, "rb")))
        except Exception:                                          # noqa: BLE001
            pass
    return {k: v for k, v in cache.items() if isinstance(v, str) and v}


def fetch(acc):
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    for k in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode()
            return "".join(l.strip() for l in txt.split("\n")[1:])
        except Exception:                                          # noqa: BLE001
            time.sleep(1.5 * (k + 1))
    return ""


# negatives
def merge(iv):
    if not iv:
        return []
    iv = sorted(iv)
    out = [iv[0]]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def segments(n, intervals, flank):
    m = merge([(max(1, s - flank), min(n, e + flank)) for s, e in intervals])
    segs, cur = [], 1
    for s, e in m:
        if s > cur:
            segs.append((cur, s - 1))
        cur = max(cur, e + 1)
    if cur <= n:
        segs.append((cur, n))
    return segs


# features
def build_index(ks):
    idx, i = {}, 0
    for k in ks:
        for t in _prod(k):
            idx[t] = i
            i += 1
    return idx


def _prod(k):
    if k == 1:
        return list(AAS)
    out = [""]
    for _ in range(k):
        out = [p + a for p in out for a in AAS]
    return out


def featurize(seqs, idx, ks):
    X = np.zeros((len(seqs), len(idx)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for k in ks:
            for i in range(len(s) - k + 1):
                j = idx.get(s[i:i + k])
                if j is not None:
                    X[r, j] += 1.0
        X[r] /= max(1, len(s))          # normalise by peptide length
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drdp_csv")
    ap.add_argument("outdir")
    ap.add_argument("--neg-per-protein", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-fetch", type=int, default=6000)
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.outdir, exist_ok=True)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # positives
    d = pd.read_csv(args.drdp_csv)
    d["peptide"] = d.peptide.astype(str).str.upper()
    d = d[d.peptide.str.len().between(MIN_LEN, MAX_LEN)]
    d = d[d.peptide.map(lambda s: set(s) <= VALID)]
    d["uniprot_id"] = d.uniprot_id.fillna("").astype(str)
    d = d[d.uniprot_id != ""]
    pos = d.drop_duplicates("peptide")[["peptide", "uniprot_id", "locus"]]

    dq = set(pd.read_csv(f"{base}/positives_unique.csv").peptide.astype(str).str.upper())
    before = len(pos)
    pos = pos[~pos.peptide.isin(dq)].reset_index(drop=True)
    print(f"DR/DP positives: {before:,} -> {len(pos):,} after removing DQ overlap "
          f"({before-len(pos):,} dropped)", file=sys.stderr)

    # sequences
    cache = load_caches(base)
    print(f"sequence cache: {len(cache):,} proteins", file=sys.stderr)
    need = [a for a in pos.uniprot_id.unique() if a not in cache]
    print(f"fetching {min(len(need), args.max_fetch):,} missing sequences", file=sys.stderr)
    cpath = os.path.join(args.outdir, "seq_cache.json")
    if os.path.exists(cpath):
        cache.update(json.load(open(cpath)))
        need = [a for a in pos.uniprot_id.unique() if a not in cache]
    for i, a in enumerate(need[:args.max_fetch]):
        cache[a] = fetch(a)
        if i % 250 == 0 and i:
            json.dump(cache, open(cpath, "w"))
            print(f"  {i}/{min(len(need), args.max_fetch)}", file=sys.stderr)
        time.sleep(0.1)
    json.dump(cache, open(cpath, "w"))

    # locate positives, build negatives
    intervals = collections.defaultdict(list)
    kept = []
    for pep, acc, loc in pos.itertuples(index=False):
        seq = cache.get(acc, "")
        if not seq:
            continue
        i = seq.find(pep)
        if i < 0:
            continue
        intervals[acc].append((i + 1, i + len(pep)))
        kept.append((pep, acc, loc))
    P = pd.DataFrame(kept, columns=["peptide", "uniprot_id", "locus"])
    print(f"positives located in source protein: {len(P):,} "
          f"from {P.uniprot_id.nunique():,} proteins", file=sys.stderr)

    len_pool = P.peptide.str.len().values            # empirical positive lengths
    all_pos = set(P.peptide)
    negs, seen = [], set()
    for acc, ivs in intervals.items():
        seq = cache[acc]
        segs = [(s, e) for s, e in segments(len(seq), ivs, FLANK) if e - s + 1 >= MIN_LEN]
        if not segs:
            continue
        w = [e - s + 1 for s, e in segs]
        made, tries = 0, 0
        while made < args.neg_per_protein and tries < 400:
            tries += 1
            s0, e0 = random.choices(segs, weights=w, k=1)[0]
            L = e0 - s0 + 1
            plen = int(rng.choice(len_pool))          # LENGTH-MATCHED to positives
            if L < plen:
                continue
            st = s0 + random.randint(0, L - plen)
            cand = seq[st - 1:st + plen - 1]
            if cand in all_pos or cand in seen or not set(cand) <= VALID:
                continue
            seen.add(cand)
            negs.append((cand, acc))
            made += 1
    N = pd.DataFrame(negs, columns=["peptide", "uniprot_id"])
    print(f"negatives: {len(N):,}", file=sys.stderr)

    df = pd.concat([
        P.assign(label=1),
        N.assign(label=0, locus="NEG"),
    ], ignore_index=True)
    df["L"] = df.peptide.str.len()
    print(f"\nlength check: positives median {df[df.label==1].L.median():.0f}, "
          f"negatives median {df[df.label==0].L.median():.0f}", file=sys.stderr)
    print(f"  length-alone ROC-AUC: {roc_auc_score(df.label, -df.L):.4f}",
          file=sys.stderr)

    # protein-grouped split
    prots = sorted(df.uniprot_id.unique())
    rng.shuffle(prots)
    ntr = int(0.8 * len(prots))
    train_p = set(prots[:ntr])
    df["split"] = np.where(df.uniprot_id.isin(train_p), "train", "test")
    df.to_csv(os.path.join(args.outdir, "prefilter_dataset.csv"), index=False)
    print(f"split: train {int((df.split=='train').sum()):,} | "
          f"test {int((df.split=='test').sum()):,}", file=sys.stderr)

    # train: 2-mer vs 2+3-mer
    tr, te = df[df.split == "train"], df[df.split == "test"]
    results = {}
    for name, ks in [("2mer", (2,)), ("2mer+3mer", (2, 3))]:
        idx = build_index(ks)
        Xtr = featurize(tr.peptide.tolist(), idx, ks)
        Xte = featurize(te.peptide.tolist(), idx, ks)
        clf = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
        clf.fit(Xtr, tr.label.values)
        p = clf.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(te.label.values, p)
        results[name] = {"auc": auc, "pr": average_precision_score(te.label.values, p),
                         "n_features": len(idx), "clf": clf, "idx": idx, "ks": ks}
        print(f"  {name:<10} features {len(idx):>5}  held-out ROC-AUC {auc:.4f}  "
              f"PR-AUC {results[name]['pr']:.4f}", file=sys.stderr)

    best = "2mer" if results["2mer"]["auc"] >= results["2mer+3mer"]["auc"] - 0.005 else "2mer+3mer"
    print(f"\nselected: {best}  (2-mer preferred unless 3-mers gain >0.005 AUC)",
          file=sys.stderr)
    B = results[best]
    with open(os.path.join(args.outdir, "prefilter_model.pkl"), "wb") as fh:
        pickle.dump({"clf": B["clf"], "kmer_index": B["idx"], "k_values": list(B["ks"]),
                     "featurize": "counts / peptide_length",
                     "heldout_auc": B["auc"], "trained_on": "SysteMHC DR+DP, DQ excluded"}, fh)

    # THE DECIDING MEASUREMENT
    print("\n" + "=" * 74, file=sys.stderr)
    print("RECALL BY LOCUS AT EACH CUT", file=sys.stderr)
    print("=" * 74, file=sys.stderr)
    dqp = pd.read_csv(f"{base}/positives_unique.csv")
    dqp["peptide"] = dqp.peptide.astype(str).str.upper()
    dqp = dqp[dqp.peptide.str.len().between(MIN_LEN, MAX_LEN)]
    dqp = dqp[dqp.peptide.map(lambda s: set(s) <= VALID)]
    dq_pep = dqp.peptide.drop_duplicates().sample(
        n=min(20000, dqp.peptide.nunique()), random_state=args.seed).tolist()

    te_neg = te[te.label == 0].peptide.tolist()
    pools = {
        "DR/DP held-out": te[(te.label == 1)].peptide.tolist(),
        "DQ (never seen)": dq_pep,
    }
    Xneg = featurize(te_neg, B["idx"], B["ks"])
    sneg = B["clf"].predict_proba(Xneg)[:, 1]
    rows = []
    for nm, peps in pools.items():
        Xp = featurize(peps, B["idx"], B["ks"])
        sp = B["clf"].predict_proba(Xp)[:, 1]
        pool = np.concatenate([sp, sneg])
        for cut in (1, 5, 10, 25):
            thr = np.percentile(pool, 100 - cut)
            rows.append({"ligands": nm, "n": len(peps), f"cut": f"top {cut}%",
                         "recall": round(float((sp >= thr).mean()), 4)})
    R = pd.DataFrame(rows).pivot(index="ligands", columns="cut", values="recall")
    R = R[["top 1%", "top 5%", "top 10%", "top 25%"]]
    print(R.to_string(), file=sys.stderr)
    R.to_csv(os.path.join(args.outdir, "recall_by_locus.csv"))
    print(f"\nartifacts -> {args.outdir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
