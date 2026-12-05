#!/usr/bin/env python3
"""Build the independent benchmark set: DQ-restricted positives plus
length-matched decoys from their own source proteins. Needs network.

Usage:
    mimiq bench-build INDEPENDENT_CSV OUTDIR [options]

    --n-per-protein N   decoys sampled per source protein (default 10)
    --min-len N         shortest peptide kept (default 13)
    --max-len N         longest peptide kept (default 25)
    --flank N           residues masked either side of a ligand (default 2)
    --seed N            RNG seed (default 42)

Example:
    mimiq bench-build iedb_dq_independent.csv bench_out/ --n-per-protein 10

INDEPENDENT_CSV is the IEDB export and needs peptide, uniprot, pubmed_id and
mhc_allele_name. Source sequences are fetched from the UniProt REST API and
cached in OUTDIR/uniprot_seq_cache.json, so only the first run needs network.

Writes into OUTDIR:
    independent_benchmark.csv   peptide, uniprot, pubmed_id,
        mhc_allele_name, label, length, naive_to_both
    uniprot_seq_cache.json      the fetched sequences

Decoys come from this repository's own masking procedure, so no external tool
has trained on them. naive_to_both marks studies published after both external
tools were released; a decoy inherits it when its protein contributed only
such ligands. Peptides are deduplicated last, so a colliding decoy is dropped.
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.request

import pandas as pd

UA = "Mozilla/5.0 (academic research)"
# Studies post-dating the NetMHCIIpan-4.0 training window.
RECENT_PMIDS = {40684438, 36605211, 35486722, 35494241}


def fetch_seq(acc, cache):
    if acc in cache:
        return cache[acc]
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                txt = r.read().decode()
            seq = "".join(l.strip() for l in txt.split("\n")[1:])
            cache[acc] = seq
            return seq
        except Exception:                                          # noqa: BLE001
            time.sleep(2 * (k + 1))
    cache[acc] = ""
    return ""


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


def unmasked_segments(n, intervals, flank):
    ext = [(max(1, s - flank), min(n, e + flank)) for s, e in intervals]
    m = merge(ext)
    segs, cur = [], 1
    for s, e in m:
        if s > cur:
            segs.append((cur, s - 1))
        cur = max(cur, e + 1)
    if cur <= n:
        segs.append((cur, n))
    return segs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("independent_csv")
    ap.add_argument("outdir")
    ap.add_argument("--n-per-protein", type=int, default=10)
    ap.add_argument("--min-len", type=int, default=13)
    ap.add_argument("--max-len", type=int, default=25)
    ap.add_argument("--flank", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    random.seed(args.seed)

    pos = pd.read_csv(args.independent_csv)
    pos["peptide"] = pos["peptide"].astype(str).str.upper()
    print(f"independent positives: {len(pos)} from {pos.uniprot.nunique()} proteins",
          file=sys.stderr)

    cache_path = os.path.join(args.outdir, "uniprot_seq_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    accs = sorted(pos["uniprot"].dropna().unique())
    print(f"fetching {len(accs)} protein sequences (cached: {len(cache)})", file=sys.stderr)
    for i, a in enumerate(accs):
        fetch_seq(a, cache)
        if i % 100 == 0 and i:
            json.dump(cache, open(cache_path, "w"))
            print(f"  {i}/{len(accs)}", file=sys.stderr)
        time.sleep(0.12)
    json.dump(cache, open(cache_path, "w"))

    # locate each ligand in its protein
    intervals, kept = {}, []
    for _, r in pos.iterrows():
        seq = cache.get(str(r["uniprot"]), "")
        if not seq:
            continue
        idx = seq.find(r["peptide"])
        if idx < 0:
            continue
        intervals.setdefault(r["uniprot"], []).append((idx + 1, idx + len(r["peptide"])))
        kept.append(r)
    pos_ok = pd.DataFrame(kept)
    print(f"positives located in their source protein: {len(pos_ok)}", file=sys.stderr)

    all_pos = set(pos_ok["peptide"])
    negs, seen = [], set()
    for acc, ivs in intervals.items():
        seq = cache[acc]
        segs = [(s, e) for s, e in unmasked_segments(len(seq), ivs, args.flank)
                if e - s + 1 >= args.min_len]
        if not segs:
            continue
        w = [e - s + 1 for s, e in segs]
        made, tries = 0, 0
        while made < args.n_per_protein and tries < 500:
            tries += 1
            s0, e0 = random.choices(segs, weights=w, k=1)[0]
            L = e0 - s0 + 1
            plen = random.randint(args.min_len, min(args.max_len, L))
            if L < plen:
                continue
            st = s0 + random.randint(0, L - plen)
            cand = seq[st - 1:st + plen - 1]
            if cand in all_pos or cand in seen:
                continue
            seen.add(cand)
            negs.append({"peptide": cand, "uniprot": acc, "label": 0,
                         "pubmed_id": -1, "mhc_allele_name": ""})
            made += 1

    pos_out = pos_ok[["peptide", "uniprot", "pubmed_id", "mhc_allele_name"]].copy()
    pos_out["label"] = 1
    df = pd.concat([pos_out, pd.DataFrame(negs)], ignore_index=True)
    df["length"] = df["peptide"].str.len()
    df["naive_to_both"] = df["pubmed_id"].isin(RECENT_PMIDS)
    # a decoy is naive-to-both if its protein only contributed recent-study ligands
    recent_prot = set(pos_out[pos_out.pubmed_id.isin(RECENT_PMIDS)]["uniprot"])
    other_prot = set(pos_out[~pos_out.pubmed_id.isin(RECENT_PMIDS)]["uniprot"])
    only_recent = recent_prot - other_prot
    df.loc[(df.label == 0) & (df.uniprot.isin(only_recent)), "naive_to_both"] = True

    df = df.drop_duplicates(subset=["peptide"]).reset_index(drop=True)
    df.to_csv(os.path.join(args.outdir, "independent_benchmark.csv"), index=False)

    print("\n" + "=" * 68, file=sys.stderr)
    print("INDEPENDENT BENCHMARK BUILT", file=sys.stderr)
    print("=" * 68, file=sys.stderr)
    print(f"  positives {int((df.label==1).sum())}  decoys {int((df.label==0).sum())}  "
          f"base rate {df.label.mean():.3f}", file=sys.stderr)
    n15 = df[df.length == 15]
    print(f"  15-mers: {len(n15)} ({int((n15.label==1).sum())} positive, "
          f"base {n15.label.mean():.3f})", file=sys.stderr)
    nb = df[df.naive_to_both]
    print(f"  naive-to-both subset: {len(nb)} ({int((nb.label==1).sum())} positive)",
          file=sys.stderr)
    print(f"\nwrote {args.outdir}/independent_benchmark.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
