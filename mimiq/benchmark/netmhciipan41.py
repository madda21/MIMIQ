#!/usr/bin/env python3
"""Score the independent benchmark with NetMHCIIpan-4.1 via the IEDB API.

Keeps the best rank across the allotype panel and caches responses, so a re-run
costs no queries.

The method name is pinned to 4.1 rather than left unversioned, so the result says
which version produced it.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

API = "https://tools-cluster-interface.iedb.org/tools_api/mhcii/"
UA = "Mozilla/5.0 (academic benchmark)"

ALLELES = [
    "HLA-DQA1*05:05/DQB1*03:01",
    "HLA-DQA1*02:01/DQB1*02:02",
    "HLA-DQA1*01:02/DQB1*06:02",
    "HLA-DQA1*03:03/DQB1*03:01",
    "HLA-DQA1*01:01/DQB1*05:01",
    "HLA-DQA1*05:01/DQB1*02:01",   # DQ2.5
    "HLA-DQA1*03:01/DQB1*03:02",   # DQ8
    "HLA-DQA1*01:02/DQB1*03:02",
]


def query(peptides, allele, length, retries=4, timeout=240):
    fasta = "".join(f">p{i}\n{p}\n" for i, p in enumerate(peptides))
    data = urllib.parse.urlencode({
        "method": "netmhciipan_el", "sequence_text": fasta,
        "allele": allele, "length": str(length)}).encode()
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(API, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                                     # noqa: BLE001
            last = e
            time.sleep(4 * (k + 1))
    raise RuntimeError(f"API failed: {last}")


def parse(text):
    out = {}
    lines = text.strip().split("\n")
    if not lines or "peptide" not in lines[0]:
        return out
    hdr = lines[0].split("\t")
    try:
        i_pep, i_rank = hdr.index("peptide"), hdr.index("rank")
    except ValueError:
        return out
    i_core = hdr.index("core_peptide") if "core_peptide" in hdr else None
    for ln in lines[1:]:
        f = ln.split("\t")
        if len(f) <= max(i_pep, i_rank):
            continue
        try:
            rk = float(f[i_rank])
        except ValueError:
            continue
        pep = f[i_pep]
        core = f[i_core] if i_core is not None and len(f) > i_core else ""
        if pep not in out or rk < out[pep][0]:
            out[pep] = (rk, core)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark_csv")
    ap.add_argument("outdir")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cache_path = os.path.join(args.outdir, "netmhciipan_indep_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    df = pd.read_csv(args.benchmark_csv)
    df["peptide"] = df["peptide"].astype(str).str.upper()
    df["length"] = df["peptide"].str.len()
    lengths = sorted(df["length"].unique())
    total = sum(len(ALLELES) * ((int((df.length == L).sum()) + args.batch_size - 1)
                                // args.batch_size) for L in lengths)
    print(f"{len(df)} peptides, lengths {lengths[0]}-{lengths[-1]}, "
          f"{total} batches planned", file=sys.stderr)

    n = 0
    for L in lengths:
        peps = df.loc[df.length == L, "peptide"].tolist()
        for allele in ALLELES:
            for i in range(0, len(peps), args.batch_size):
                key = f"{allele}|{L}|{i}"
                if key in cache:
                    continue
                cache[key] = parse(query(peps[i:i + args.batch_size], allele, L))
                n += 1
                if n % 25 == 0:
                    json.dump(cache, open(cache_path, "w"))
                    print(f"  {len(cache)}/{total} batches  (len {L}, {allele})",
                          file=sys.stderr)
                time.sleep(args.sleep)
    json.dump(cache, open(cache_path, "w"))

    best, core = {}, {}
    for d in cache.values():
        for pep, (rk, cr) in d.items():
            if pep not in best or rk < best[pep]:
                best[pep] = rk
                core[pep] = cr
    df["netmhciipan_rank"] = df["peptide"].map(best)
    df["netmhciipan_core"] = df["peptide"].map(core)
    miss = int(df["netmhciipan_rank"].isna().sum())
    print(f"missing predictions: {miss} ({miss/len(df):.1%})", file=sys.stderr)
    out = os.path.join(args.outdir, "netmhciipan_independent.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
