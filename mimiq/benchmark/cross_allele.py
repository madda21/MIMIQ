#!/usr/bin/env python3
"""Paired within-peptide DQ2.5-vs-DQ8 discrimination for the public predictors.

Produces: the cross-allotype comparison quoted in Results -- the paired
    within-peptide DQ2.5-vs-DQ8 AUC of MixMHC2pred v2.1 and NetMHCIIpan 4.0,
    4.1, 4.2 and 4.3, against this model's 0.772 on the same metric. Paired
    within peptide, so peptide-level difficulty cancels and what is left is
    whether the predictor separates the two allotypes at all.
Inputs:  xallele_out/cross_allele_scores.csv   the held-out ligand set with the
             MixMHC2pred and NetMHCIIpan-4.1 columns from the original run.
             NOT SHIPPED -- see below.
Outputs: netmhc43_out/
             netmhc43_xallele_cache.json       one entry per (peptide, allele,
                                               version); the run resumes from it
             cross_allele_scores_43.csv        every version's per-peptide scores
             cross_allele_comparison_43.csv    the paired AUC table
Run:     mimiq bench-cross-allele
Side effects: QUERIES THE IEDB API over the network, six passes over the ligand
set (three versions x two allotypes). Writes a resumable cache, so an
interrupted run does not re-query. Creates netmhc43_out/ under the working
directory.

A READER CANNOT RUN THIS FROM A CLONE. Its input is the scored ligand set from
the original benchmark run, which is not in the repository, and the IEDB API
serves whichever NetMHCIIpan build it currently hosts rather than a pinned one
-- `mimiq bench-api-version` reports which. The published table is therefore a
record of one run against one API state, and this file documents how that run
was made rather than offering to repeat it. Versions 4.0 and 4.2 are queried
alongside 4.1 and 4.3 because the drop from 4.1 to 4.3 on this metric is large
and surprising; the full series shows whether it is a trend or a one-off.
"""
import json, os, sys, time, urllib.parse, urllib.request
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

API = "https://tools-cluster-interface.iedb.org/tools_api/mhcii/"
UA = "Mozilla/5.0 (research; peptide benchmarking)"
DQ25 = "HLA-DQA1*05:01/DQB1*02:01"
DQ8 = "HLA-DQA1*03:01/DQB1*03:02"
METHOD = "netmhciipan_el-4.3"
OUT = "netmhc43_out"
SRC = os.path.join("xallele_out", "cross_allele_scores.csv")


def query(peptides, allele, length, retries=5, timeout=300, method=None):
    fasta = "".join(f">p{i}\n{p}\n" for i, p in enumerate(peptides))
    data = urllib.parse.urlencode({"method": method or METHOD, "sequence_text": fasta,
                                   "allele": allele, "length": str(length)}).encode()
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(API, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                                     # noqa: BLE001
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"API failed: {last}")


def parse(text):
    lines = text.strip().split("\n")
    if not lines or "peptide" not in lines[0]:
        return {}
    hdr = lines[0].split("\t")
    ip, ir = hdr.index("peptide"), hdr.index("rank")
    out = {}
    for line in lines[1:]:
        f = line.split("\t")
        if len(f) <= max(ip, ir):
            continue
        try:
            v = float(f[ir])
        except ValueError:
            continue
        if f[ip] not in out or v < out[f[ip]]:
            out[f[ip]] = v
    return out


def scores(peps, allele, cache, cp, batch=40, method=None):
    by_len = {}
    for p in peps:
        by_len.setdefault(len(p), []).append(p)
    got = {}
    for L, group in sorted(by_len.items()):
        for i in range(0, len(group), batch):
            chunk = group[i:i + batch]
            key = f"{method or METHOD}|{allele}|{L}|{i}|{len(chunk)}"
            if key in cache:
                got.update(cache[key]); continue
            res = {k: v for k, v in parse(query(chunk, allele, L, method=method)).items()
                   if k in set(chunk)}
            cache[key] = res
            got.update(res)
            json.dump(cache, open(cp, "w"))
            print(f"    {allele} L{L} {i+len(chunk)}/{len(group)}", file=sys.stderr, flush=True)
            time.sleep(1.0)
    return got


def paired_auc(df, c25, c8):
    d = df.dropna(subset=[c25, c8]).copy()
    d["pref25"] = d[c8] - d[c25]                    # lower rank = better
    y = (d["set"] == "dq25").astype(int).values
    auc = roc_auc_score(y, d.pref25.values)
    _, p = mannwhitneyu(d[d.set == "dq25"].pref25, d[d.set == "dq8"].pref25,
                        alternative="greater")
    return auc, len(d), p


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(SRC):
        print(f"mimiq bench-cross-allele: {SRC} is absent.\n"
              f"It is the scored held-out ligand set from the original benchmark "
              f"run and is not part of the repository; see this module's "
              f"docstring. Nothing to do.", file=sys.stderr)
        return 69
    Q = pd.read_csv(SRC)
    print(f"reusing {len(Q)} held-out ligands "
          f"({(Q.set=='dq25').sum()} DQ2.5-only, {(Q.set=='dq8').sum()} DQ8-only)",
          file=sys.stderr)
    cp = os.path.join(OUT, "netmhc43_xallele_cache.json")
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    # 4.0 and 4.2 are queried too: the drop from 4.1 to 4.3 on this metric is
    # large and surprising, so the full version series shows whether it is a
    # trend or a one-off.
    for ver in ("4.0", "4.2", "4.3"):
        for tag, al in ((f"net{ver.replace('.','')}_dq25", DQ25),
                        (f"net{ver.replace('.','')}_dq8", DQ8)):
            Q[tag] = Q.peptide.map(scores(list(Q.peptide), al, cache, cp,
                                          method=f"netmhciipan_el-{ver}"))
    Q.to_csv(os.path.join(OUT, "cross_allele_scores_43.csv"), index=False)

    rows = []
    for name, c25, c8 in [("MixMHC2pred v2.1", "mix_dq25", "mix_dq8"),
                          ("NetMHCIIpan-4.0", "net40_dq25", "net40_dq8"),
                          ("NetMHCIIpan-4.1 (the original run)", "net_dq25", "net_dq8"),
                          ("NetMHCIIpan-4.2", "net42_dq25", "net42_dq8"),
                          ("NetMHCIIpan-4.3", "net43_dq25", "net43_dq8")]:
        auc, n, p = paired_auc(Q, c25, c8)
        rows.append({"method": name, "n": n,
                     "paired_cross_allele_auc": round(auc, 4), "p": p})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "cross_allele_comparison_43.csv"), index=False)
    print("\n" + "=" * 84)
    print("CROSS-ALLOTYPE DISCRIMINATION -- DQ2.5 vs DQ8, paired within-peptide")
    print("=" * 84)
    print(R.to_string(index=False))
    print("\n  ours (allele-conditioned model, same paired metric): 0.772")
    print("  a tool that only recognises good class II binders scores 0.50 here")

    # 4.1 vs 4.3 agreement
    for a, b in (("net_dq25", "net43_dq25"), ("net_dq8", "net43_dq8")):
        r = np.corrcoef(Q[a].rank(), Q[b].rank())[0, 1]
        print(f"  rank corr {a} vs {b}: {r:+.3f}")


if __name__ == "__main__":
    sys.exit(main())
