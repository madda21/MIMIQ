#!/usr/bin/env python3
"""finds exact 9-mer core matches against the human proteome and writes proteome_mimicry_hits.csv and proteome_mimicry_summary.csv."""

import argparse
import collections
import math
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from ..paths import REFERENCE

CORE = 9
AAS = "ACDEFGHIKLMNPQRSTVWY"
_IDX = None


def shannon(s):
    c = collections.Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def maxrun(s):
    return max(len(m.group(0)) for m in re.finditer(r"(.)\1*", s))


def read_fasta(path):
    acc, buf = None, []
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    yield acc, "".join(buf)
                p = line[1:].split()[0].split("|")
                acc = p[1] if len(p) > 2 else p[0]
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        yield acc, "".join(buf)


def build_index(path):
    idx = {}
    n = 0
    for acc, seq in read_fasta(path):
        seq = seq.upper()
        n += 1
        for i in range(len(seq) - CORE + 1):
            c = seq[i:i + CORE]
            if c not in idx:
                idx[c] = (acc, i + 1)
    print(f"  human index: {n:,} proteins -> {len(idx):,} distinct {CORE}-mers",
          file=sys.stderr)
    return idx


def _init(idx):
    global _IDX
    _IDX = idx


def work(job):
    peps, meta, seed = job
    rng = np.random.default_rng(seed)
    rows = []
    n_pep_hit = n_null_match = n_null_pep = 0
    for i, p in enumerate(peps):
        pep_run = maxrun(p)
        got = 0
        for k in range(len(p) - CORE + 1):
            c = p[k:k + CORE]
            hit = _IDX.get(c)
            if hit:
                got += 1
                r = dict(meta[i])
                r.update(bact_core=c, human_uniprot=hit[0], human_pos=hit[1],
                         core_offset=k, register=k + 1, max_run=pep_run,
                         core_entropy=shannon(c), core_max_run=maxrun(c))
                rows.append(r)
        if got:
            n_pep_hit += 1
        sh = "".join(rng.permutation(list(p)))
        ngot = 0
        for k in range(len(sh) - CORE + 1):
            if sh[k:k + CORE] in _IDX:
                ngot += 1
        n_null_match += ngot
        if ngot:
            n_null_pep += 1
    return rows, n_pep_hit, n_null_match, n_null_pep, len(peps)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidates_csv",
                    help="needs a peptide column; dq, pf, n_strains, rep and start are carried "
                         "through when present")
    ap.add_argument("human_fasta",
                    help="")
    ap.add_argument("outdir",
                    help="receives proteome_mimicry_hits.csv and proteome_mimicry_summary.csv")
    ap.add_argument("--ligands",
                    default=os.path.join(REFERENCE, "observed_peptides.csv"),
                    help="observed DQ ligands (peptide,uniprot_id), for the "
                         "restricted comparison. Only the peptide column is read "
                         "here; annotate.py reads uniprot_id from the same file.")
    ap.add_argument("--workers", type=int, default=0,
                    help="worker processes, 0 for every core (default 0)")
    ap.add_argument("--chunk", type=int, default=20000,
                    help="peptides per worker task (default 20000)")
    ap.add_argument("--null-reps", type=int, default=3,
                    help="composition-preserving null replicates (default 3)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    nw = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))

    print("building human proteome index...", file=sys.stderr)
    idx = build_index(args.human_fasta)

    lig = pd.read_csv(args.ligands)
    ligc = set()
    for p in lig.peptide.astype(str).str.upper():
        for i in range(len(p) - CORE + 1):
            ligc.add(p[i:i + CORE])
    print(f"  observed DQ ligand cores: {len(ligc):,} "
          f"({100*len(ligc)/len(idx):.2f}% of the proteome index)", file=sys.stderr)

    C = pd.read_csv(args.candidates_csv)

    ALIASES = {"dq_mean_logit": "dq", "prefilter_score": "pf",
               "protein_id": "rep"}
    renames = {src: dst for src, dst in ALIASES.items()
               if src in C.columns and dst not in C.columns}
    if renames:
        C = C.rename(columns=renames)
        print(f"  canonicalised columns: {renames}", file=sys.stderr)

    C["peptide"] = C.peptide.astype(str).str.upper()
    C["entropy"] = C.peptide.map(shannon)
    print(f"candidates: {len(C):,}", file=sys.stderr)

    keep = [c for c in ("peptide", "dq", "pf", "n_strains", "rep", "start", "entropy")
            if c in C.columns]
    recs = C[keep].to_dict("records")
    peps = C.peptide.tolist()

    def jobs(seed0):
        for i in range(0, len(peps), args.chunk):
            yield (peps[i:i + args.chunk], recs[i:i + args.chunk], seed0 + i)

    allrows, t0 = [], time.time()
    obs_pep = 0
    nm1 = np1 = 0
    with mp.Pool(nw, initializer=_init, initargs=(idx,)) as pool:
        done = 0
        for rows, nph, nnm, nnp, n in pool.imap_unordered(work, jobs(1), chunksize=1):
            allrows.extend(rows)
            done += n
            obs_pep += nph
            nm1 += nnm
            np1 += nnp
            if done % 2_000_000 < args.chunk:
                print(f"  {done:,}/{len(peps):,} | {obs_pep:,} peptides / "
                      f"{len(allrows):,} matches ({(time.time()-t0)/60:.1f} min)",
                      file=sys.stderr)
        null_m, null_p = [nm1], [np1]
        for r in range(1, args.null_reps):
            tm = tp = 0
            for _, _, nnm, nnp, _ in pool.imap_unordered(work, jobs(1000 * (r + 1)),
                                                         chunksize=1):
                tm += nnm
                tp += nnp
            null_m.append(tm)
            null_p.append(tp)
            print(f"  null rep {r+1}: {tp:,} peptides / {tm:,} matches",
                  file=sys.stderr)
    H = pd.DataFrame(allrows)
    H.to_csv(os.path.join(args.outdir, "proteome_mimicry_hits.csv"), index=False)

    obs_match = len(H)
    exp_m, sd_m = float(np.mean(null_m)), float(np.std(null_m))
    exp_p, sd_p = float(np.mean(null_p)), float(np.std(null_p))
    print("\n" + "=" * 88, file=sys.stderr)
    print("EXACT 9-mer MIMICRY vs THE FULL HUMAN PROTEOME", file=sys.stderr)
    print("  every count is given in BOTH units: PEPTIDES and MATCHES.", file=sys.stderr)
    print("  a peptide contributes one row per matching register, so matches >= peptides.",
          file=sys.stderr)
    print("=" * 88, file=sys.stderr)
    print(f"  candidates scanned            : {len(peps):,}", file=sys.stderr)
    print(f"  with >= 1 exact match (PEPTIDES): {obs_pep:,} "
          f"({100*obs_pep/len(peps):.3f}% of candidates)", file=sys.stderr)
    print(f"  matching registers    (MATCHES) : {obs_match:,}", file=sys.stderr)
    print(f"  matches per matched peptide     : "
          f"{obs_match/obs_pep:.4f}" if obs_pep else "  matches per matched peptide     : n/a",
          file=sys.stderr)
    print(f"  expected by chance    (PEPTIDES): {exp_p:,.0f} (sd {sd_p:,.0f}, "
          f"{len(null_p)} reps)", file=sys.stderr)
    print(f"  expected by chance    (MATCHES) : {exp_m:,.0f} (sd {sd_m:,.0f}, "
          f"{len(null_m)} reps)", file=sys.stderr)
    if exp_p:
        print(f"  enrichment            (PEPTIDES): {obs_pep/exp_p:.2f}x", file=sys.stderr)
    if exp_m:
        print(f"  enrichment            (MATCHES) : {obs_match/exp_m:.2f}x", file=sys.stderr)
    if obs_pep:
        print(f"  attributable to chance (PEPTIDES): {100*exp_p/obs_pep:.1f}%", file=sys.stderr)
    if obs_match:
        print(f"  attributable to chance (MATCHES) : {100*exp_m/obs_match:.1f}%", file=sys.stderr)
    if len(H):
        print(f"  distinct human proteins : {H.human_uniprot.nunique():,}", file=sys.stderr)
        print(f"  distinct bacterial cores: {H.bact_core.nunique():,}", file=sys.stderr)
        print(f"  distinct registers used : "
              f"{sorted(H.register.unique().tolist())}", file=sys.stderr)
        inlig = H.bact_core.isin(ligc)
        print(f"\n  core is ALSO an observed DQ ligand core: "
              f"{int(H.loc[inlig, 'peptide'].nunique()):,} peptides / "
              f"{int(inlig.sum()):,} matches ({100*inlig.mean():.1f}% of matches)",
              file=sys.stderr)
        print(f"  (the observed-ligand search would have found only these)",
              file=sys.stderr)
        lo = H.entropy < 3.0
        print(f"\n  entropy < 3.0 bits (STRATIFICATION, nothing dropped): "
              f"{int(H.loc[lo, 'peptide'].nunique()):,} peptides / {int(lo.sum()):,} "
              f"matches ({100*lo.mean():.1f}% of matches)", file=sys.stderr)
        for t in (3, 4, 5):
            hi = H.max_run > t
            print(f"  15-mer max homopolymer run > {t} (STRATIFICATION): "
                  f"{int(H.loc[hi, 'peptide'].nunique()):,} peptides / "
                  f"{int(hi.sum()):,} matches", file=sys.stderr)
        cols = [c for c in ("peptide", "dq", "pf", "n_strains", "bact_core",
                            "human_uniprot", "entropy") if c in H.columns]
        sortcol = next((c for c in ("dq", "pf", "score") if c in H.columns), None)
        if sortcol:
            print(f"\n  TOP HITS BY {sortcol.upper()}", file=sys.stderr)
            print(H.sort_values(sortcol, ascending=False).head(20)[cols]
                  .to_string(index=False), file=sys.stderr)
        else:
            print("\n  (no dq/pf/score column in the candidate file; top-hit table skipped)",
                  file=sys.stderr)
    pd.DataFrame([{"unit": "peptides", "observed": obs_pep, "null_mean": exp_p,
                   "null_sd": sd_p,
                   "enrichment": obs_pep / exp_p if exp_p else np.nan,
                   "pct_chance": 100 * exp_p / obs_pep if obs_pep else np.nan,
                   "n_candidates": len(peps), "null_reps": len(null_p)},
                  {"unit": "matches", "observed": obs_match, "null_mean": exp_m,
                   "null_sd": sd_m,
                   "enrichment": obs_match / exp_m if exp_m else np.nan,
                   "pct_chance": 100 * exp_m / obs_match if obs_match else np.nan,
                   "n_candidates": len(peps), "null_reps": len(null_m)}]).to_csv(
        os.path.join(args.outdir, "proteome_mimicry_summary.csv"), index=False)
    print(f"\nwrote {args.outdir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
