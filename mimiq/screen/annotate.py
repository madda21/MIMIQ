#!/usr/bin/env python3
"""merges matched cores into mimicry regions, annotates them and tests enrichment, writing mimicry_regions.csv and a pathway_enrichment.csv of its own, not the one deposited at Zenodo."""

import argparse
import collections
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from ..paths import REFERENCE

UNIPROT = "https://rest.uniprot.org/uniprotkb/"


def fetch_annotations(accs, chunk=90, cache_path=None, offline=False,
                      allow_missing=False):
    if cache_path is None:
        cache_path = os.environ.get("UNIPROT_ANN_CACHE") or None
    if not offline:
        offline = os.environ.get("UNIPROT_ANN_OFFLINE", "") not in ("", "0")
    if not allow_missing:
        allow_missing = os.environ.get("UNIPROT_ANN_ALLOW_MISSING", "") not in ("", "0")
    print(f"  annotation: cache={cache_path or '<none>'} offline={offline} "
          f"allow_missing={allow_missing}", file=sys.stderr)

    accs = list(accs)
    out = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path) as fh:
                cached = json.load(fh)
        except Exception as e:                                      # noqa: BLE001
            print(f"FATAL: annotation cache {cache_path} is unreadable: {e}",
                  file=sys.stderr)
            sys.exit(66)
        out.update({a: cached[a] for a in accs if a in cached})
        print(f"  cache supplied {len(out):,} of {len(accs):,} accessions",
              file=sys.stderr)
    elif offline:
        print(f"FATAL: offline annotation requested but no cache at "
              f"{cache_path or '<unset>'}", file=sys.stderr)
        sys.exit(66)

    todo = [a for a in accs if a not in out]
    if offline and todo:
        print(f"  offline: {len(todo):,} requested accessions are absent from the "
              f"cache and will NOT be queried", file=sys.stderr)
        todo = []

    fields = "accession,gene_primary,protein_name,go_id,go,keyword,cc_subcellular_location"
    received = 0
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        q = " OR ".join(f"accession:{a}" for a in batch)
        url = (UNIPROT + "search?query=" + urllib.parse.quote(q) +
               f"&fields={fields}&format=json&size={chunk}")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=90) as fh:
                    data = json.loads(fh.read())
                break
            except Exception as e:                                  # noqa: BLE001
                if attempt == 3:
                    print(f"  UniProt failed for batch {i}: {e}", file=sys.stderr)
                    data = {"results": []}
                    break
                time.sleep(3 * (attempt + 1))
        results = data.get("results", [])
        if len(results) != len(batch):
            print(f"  SHORT BATCH at {i}: requested {len(batch)}, "
                  f"received {len(results)}", file=sys.stderr)
        received += len(results)
        for r in results:
            acc = r["primaryAccession"]
            genes = r.get("genes") or []
            gene = (genes[0].get("geneName", {}) or {}).get("value", "") if genes else ""
            pn = ((r.get("proteinDescription", {}) or {}).get("recommendedName", {}) or {})
            name = (pn.get("fullName", {}) or {}).get("value", "")
            gos = []
            for x in r.get("uniProtKBCrossReferences", []):
                if x.get("database") != "GO":
                    continue
                props = {p.get("key"): p.get("value") for p in x.get("properties", [])}
                gos.append((x["id"], props.get("GoTerm", "")))
            kw = [k["name"] for k in r.get("keywords", [])]
            out[acc] = {"gene": gene, "protein_name": name, "go": gos, "keywords": kw}
        print(f"  received {received:,} records of {len(todo):,} accessions queried",
              file=sys.stderr)
        time.sleep(0.4)

    missing = [a for a in accs if a not in out]

    if cache_path:
        merged = {}
        if os.path.exists(cache_path):
            with open(cache_path) as fh:
                merged.update(json.load(fh))
        merged.update(out)
        d = os.path.dirname(os.path.abspath(cache_path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(cache_path, "w") as fh:
            json.dump(merged, fh, indent=0, sort_keys=True)
            fh.write("\n")
        h5, h2 = hashlib.md5(), hashlib.sha256()
        with open(cache_path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h5.update(b)
                h2.update(b)
        print(f"  annotation cache: {len(merged):,} accessions -> {cache_path}",
              file=sys.stderr)
        print(f"    bytes  {os.path.getsize(cache_path)}", file=sys.stderr)
        print(f"    md5    {h5.hexdigest()}", file=sys.stderr)
        print(f"    sha256 {h2.hexdigest()}", file=sys.stderr)
    else:
        print("  no cache path given, so no annotation cache was written and this "
              "run is not reproducible offline", file=sys.stderr)

    if missing:
        print(f"  {len(missing):,} of {len(accs):,} accessions were REQUESTED AND "
              f"NOT RETURNED:", file=sys.stderr)
        for a in missing:
            print(f"    {a}", file=sys.stderr)
        if not allow_missing:
            print("FATAL: incomplete annotation. Pass allow_missing=True "
                  "(--allow-missing-annotations, or UNIPROT_ANN_ALLOW_MISSING=1) "
                  "to proceed anyway, so that proceeding is recorded rather than "
                  "silent.", file=sys.stderr)
            sys.exit(65)
        print("  proceeding anyway: allow_missing was set explicitly.",
              file=sys.stderr)

    return out


def merge_regions(cores):
    idx = {c: i for i, c in enumerate(cores)}
    parent = list(range(len(cores)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    six = collections.defaultdict(list)
    for c in cores:
        for j in range(len(c) - 5):
            six[c[j:j + 6]].append(idx[c])
    for members in six.values():
        for m in members[1:]:
            union(members[0], m)
    return {c: find(idx[c]) for c in cores}


def hypergeom_sf(k, M, n, N):
    from math import lgamma

    def lc(a, b):
        if b < 0 or b > a:
            return -np.inf
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)
    tot = 0.0
    denom = lc(M, N)
    for i in range(k, min(n, N) + 1):
        tot += np.exp(lc(n, i) + lc(M - n, N - i) - denom)
    return float(min(1.0, max(0.0, tot)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hits_csv",
                    help="needs n_mismatch, bact_core, human_uniprot, human_peptide, peptide, "
                         "n_strains and dq")
    ap.add_argument("outdir",
                    help="receives mimicry_regions.csv and pathway_enrichment.csv")
    ap.add_argument("--positives",
                    default=os.path.join(REFERENCE, "observed_peptides.csv"),
                    help="the observed DQ ligand set (peptide,uniprot_id). Only "
                         "uniprot_id is read here, to build the enrichment "
                         "background of DQ-ligand source proteins.")
    ap.add_argument("--max-mismatch", type=int, default=0,
                    help="keep hits at this mismatch count or below (0)")
    ap.add_argument("--min-term-size", type=int, default=3,
                    help="minimum background proteins per term (3)")
    ap.add_argument("--annotation-cache", default=None,
                    help="JSON cache of the UniProt annotation map; written at "
                         "the end of every fetch and read instead of querying "
                         "when it covers the request. Default: "
                         "OUTDIR/uniprot_annotations_cache.json")
    ap.add_argument("--offline-annotations", action="store_true",
                    help="never query UniProt; use the cache only, and exit 66 "
                         "if it is absent")
    ap.add_argument("--allow-missing-annotations", action="store_true",
                    help="proceed when accessions were requested and not "
                         "returned, instead of exiting 65")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    H = pd.read_csv(args.hits_csv)
    E = H[H.n_mismatch <= args.max_mismatch].copy()
    print(f"{len(E):,} hits at <= {args.max_mismatch} mismatch | "
          f"{E.bact_core.nunique()} distinct cores | "
          f"{E.human_uniprot.nunique()} human proteins", file=sys.stderr)

    E["region"] = ""
    for prot, sub in E.groupby("human_uniprot"):
        m = merge_regions(sorted(sub.bact_core.unique()))
        E.loc[sub.index, "region"] = [f"{prot}_r{m[c]}" for c in sub.bact_core]
    n_reg = E.region.nunique()
    print(f"after merging overlapping cores: {n_reg} independent mimicry regions",
          file=sys.stderr)

    R = (E.groupby(["human_uniprot", "region"])
          .agg(n_hits=("peptide", "size"), n_cores=("bact_core", "nunique"),
               n_bact_strains=("n_strains", "sum"), max_dq=("dq", "max"),
               example_bact_peptide=("peptide", "first"),
               example_core=("bact_core", "first"),
               human_peptide=("human_peptide", "first"))
          .reset_index().sort_values("max_dq", ascending=False))

    hit_prots = sorted(E.human_uniprot.unique())
    pos = pd.read_csv(args.positives)
    bg_prots = sorted(set(pos.uniprot_id.astype(str)) - {"nan"})
    print(f"\nbackground: {len(bg_prots):,} DQ-ligand source proteins", file=sys.stderr)
    print("fetching UniProt annotation for hits...", file=sys.stderr)
    _cache = args.annotation_cache or os.path.join(
        args.outdir, "uniprot_annotations_cache.json")
    _akw = dict(cache_path=_cache, offline=args.offline_annotations,
                allow_missing=args.allow_missing_annotations)
    ann_hit = fetch_annotations(hit_prots, **_akw)
    print("fetching UniProt annotation for background...", file=sys.stderr)
    ann_bg = fetch_annotations(bg_prots, **_akw)

    R["gene"] = R.human_uniprot.map(lambda a: ann_hit.get(a, {}).get("gene", ""))
    R["protein_name"] = R.human_uniprot.map(lambda a: ann_hit.get(a, {}).get("protein_name", ""))
    R.to_csv(os.path.join(args.outdir, "mimicry_regions.csv"), index=False)

    def term_map(ann):
        d = collections.defaultdict(set)
        for acc, a in ann.items():
            for gid, gname in a.get("go", []):
                d[f"{gid}|{gname}"].add(acc)
            for k in a.get("keywords", []):
                d[f"KW|{k}"].add(acc)
        return d

    bg_terms = term_map(ann_bg)
    hit_terms = term_map(ann_hit)
    M = len(ann_bg)
    N = len([a for a in hit_prots if a in ann_bg])
    rows = []
    for t, hits_in_t in hit_terms.items():
        n = len(bg_terms.get(t, ()))
        k = len(hits_in_t & set(bg_terms.get(t, ())))
        if n < args.min_term_size or k < 2:
            continue
        p = hypergeom_sf(k, M, n, N)
        rows.append({"term": t, "k_hits": k, "n_background": n,
                     "expected": round(N * n / M, 2),
                     "fold": round((k / N) / (n / M), 2) if n else np.nan,
                     "p_hypergeom": p,
                     "genes": ",".join(sorted(ann_hit[a]["gene"] or a
                                              for a in hits_in_t & set(bg_terms.get(t, ()))))})
    T = pd.DataFrame(rows).sort_values("p_hypergeom")
    if len(T):
        T["p_bonferroni"] = np.minimum(1.0, T.p_hypergeom * len(T))
        m_ = len(T)
        T["q_bh"] = np.minimum(1.0, T.p_hypergeom.values * m_ /
                               (np.arange(m_) + 1))
        T["q_bh"] = np.minimum.accumulate(T.q_bh.values[::-1])[::-1]
    T.to_csv(os.path.join(args.outdir, "pathway_enrichment.csv"), index=False)

    print("\n" + "=" * 86, file=sys.stderr)
    print(f"INDEPENDENT MIMICRY REGIONS ({n_reg}) -- top 25 by DQ score", file=sys.stderr)
    print("=" * 86, file=sys.stderr)
    cols = ["gene", "human_uniprot", "example_core", "n_cores", "n_hits",
            "max_dq", "example_bact_peptide"]
    print(R.head(25)[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"),
          file=sys.stderr)

    print("\n" + "=" * 86, file=sys.stderr)
    print("FUNCTIONAL ENRICHMENT vs the DQ-ligand source proteome "
          f"(N={N} hit proteins, M={M} background)", file=sys.stderr)
    print("=" * 86, file=sys.stderr)
    sig = T[T.q_bh < 0.05] if len(T) else T
    if len(sig):
        for _, r in sig.head(30).iterrows():
            print(f"  {r.term[:62]:<62} {r.k_hits:>3}/{r.n_background:<5} "
                  f"fold {r.fold:>5.1f}  q={r.q_bh:.2e}", file=sys.stderr)
    else:
        print("  NOTHING passes FDR 0.05 against this background.", file=sys.stderr)
        print("  That is itself the result: relative to the proteins that DQ ligands",
              file=sys.stderr)
        print("  already come from, the mimicry set is not functionally special --",
              file=sys.stderr)
        print("  it is what sequence conservation alone would deliver.", file=sys.stderr)
        if len(T):
            print("\n  (nominally strongest, uncorrected -- NOT significant:)", file=sys.stderr)
            for _, r in T.head(12).iterrows():
                print(f"    {r.term[:60]:<60} {r.k_hits:>3}/{r.n_background:<5} "
                      f"fold {r.fold:>5.1f}  p={r.p_hypergeom:.1e}", file=sys.stderr)

    print(f"\nwrote {args.outdir}/mimicry_regions.csv and pathway_enrichment.csv",
          file=sys.stderr)


if __name__ == "__main__":
    main()
