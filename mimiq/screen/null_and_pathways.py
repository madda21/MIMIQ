#!/usr/bin/env python3
r"""Stage 8 of the screen: chance-control the both-sides-presentable candidates
and test pathway enrichment. Needs the presentation checkpoints and ESM-2.

Usage:
    mimiq null CANDIDATES_CSV HUMAN_FASTA HITS_CSV SEED_MODEL_DIR OUTDIR
               [options]

    --max-run N     homopolymer-run filter on the shuffled peptide (default 3)
    --threshold X   mean-logit gate applied to both sides (default 20.0)
    --seed N        RNG seed for the shuffle (default 7)

Example:
    mimiq null out/windows.csv demo_human.fasta out/hits_with_human_dq.csv \
        models/presentation out/null --threshold 20

CANDIDATES_CSV needs a peptide column and nothing else. HITS_CSV is the
observed arm: peptide, dq, human_dq, human_window. HUMAN_FASTA must be the
proteome the hits were matched against.

Writes into OUTDIR:
    null_hits_scored.csv    the shuffled matches with dq and human_dq
    null_comparison.csv     unit, tier, observed, null, ratio,
                            chance_controlled
    pathway_enrichment.csv  the matched proteins' GO and keyword terms

A peptide contributes one row per register, so match counts are not peptide
counts, and null_comparison.csv reports both units at every tier. If HITS_CSV
was already gated on dq, the both-sides tier gets no ratio.
"""

import argparse
import collections
import glob
import os
import re
import sys
import time

import math

import numpy as np
import pandas as pd
import torch


from ..presentation.model import Net, MAX_LEN
from .annotate import fetch_annotations, hypergeom_sf
from .. import esm2

PEP_LEN, CORE = 15, 9
VALID = set("ACDEFGHIKLMNPQRSTVWY")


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


def score_peptides(peps, models, tok, esm, dev, bs=256):
    uniq = list(dict.fromkeys(peps))
    out = np.zeros((len(models), len(uniq)), np.float32)
    for i in range(0, len(uniq), bs):
        b = uniq[i:i + bs]
        enc = tok(b, return_tensors="pt", padding=True)
        with torch.no_grad():
            h = esm(input_ids=enc["input_ids"].to(dev),
                    attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
            res = h[:, 1:PEP_LEN + 1, :]
            B = res.shape[0]
            pad = torch.zeros(B, MAX_LEN, res.shape[-1], device=dev, dtype=res.dtype)
            pad[:, :PEP_LEN] = res
            mask = torch.zeros(B, MAX_LEN, dtype=torch.bool, device=dev)
            mask[:, :PEP_LEN] = True
            for k, (m, mu, sd) in enumerate(models):
                out[k, i:i + B] = m((pad - mu) / sd, mask).cpu().numpy()
    return dict(zip(uniq, out.mean(axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates_csv")
    ap.add_argument("human_fasta")
    ap.add_argument("hits_csv")
    ap.add_argument("seed_model_dir")
    ap.add_argument("outdir")
    ap.add_argument("--max-run", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)

    print("indexing human proteome...", file=sys.stderr)
    seqs = {a: s.upper() for a, s in read_fasta(args.human_fasta)}
    idx = {}
    for acc, s in seqs.items():
        for i in range(len(s) - CORE + 1):
            c = s[i:i + CORE]
            if c not in idx:
                idx[c] = (acc, i + 1)
    print(f"  {len(idx):,} distinct 9-mers", file=sys.stderr)

    C = pd.read_csv(args.candidates_csv, usecols=["peptide"])
    peps = C.peptide.astype(str).str.upper().tolist()
    print(f"candidates: {len(peps):,}", file=sys.stderr)

    print("shuffling and matching (null)...", file=sys.stderr)
    t0 = time.time()
    nrows = []
    npep = 0                                   # shuffled peptides with >= 1 match
    for n, p in enumerate(peps):
        sh = "".join(rng.permutation(list(p)))
        pep_run = maxrun(sh)
        pep_ent = shannon(sh)
        got = 0
        # No break: one row per matching register, as in the observed arm. Stopping
        # at the first would count peptides here and matches there.
        for k in range(len(sh) - CORE + 1):
            c = sh[k:k + CORE]
            hit = idx.get(c)
            if hit:
                got += 1
                nrows.append((sh, c, hit[0], hit[1], k, k + 1, pep_ent, pep_run,
                              shannon(c), maxrun(c)))
        if got:
            npep += 1
        if n and n % 5_000_000 == 0:
            print(f"  {n:,}/{len(peps):,} | {npep:,} peptides / {len(nrows):,} matches "
                  f"({(time.time()-t0)/60:.1f} min)", file=sys.stderr)
    N = pd.DataFrame(nrows, columns=["peptide", "bact_core", "human_uniprot",
                                     "human_pos", "core_offset", "register",
                                     "entropy", "max_run", "core_entropy",
                                     "core_max_run"])
    print(f"  null raw hits: {npep:,} peptides / {len(N):,} matches", file=sys.stderr)
    # max_run is already a column from the scan; it is NOT recomputed here.
    N = N[N.max_run <= args.max_run].reset_index(drop=True)
    print(f"  after run filter (<= {args.max_run}): "
          f"{N.peptide.nunique():,} peptides / {len(N):,} matches", file=sys.stderr)

    # Same window rule as the observed arm. The null must run the identical
    # pipeline, or it compares a one-step count against a two-step one.
    keep = []
    for r in N.itertuples():
        s = seqs.get(r.human_uniprot)
        p0 = int(r.human_pos) - 1
        st = max(0, min(p0 - 3, len(s) - PEP_LEN))
        w = s[st:st + PEP_LEN]
        if len(w) == PEP_LEN and set(w) <= VALID:
            # human_pos is kept, and the window's own start recorded alongside it:
            # the register-run measurement needs the match coordinate, which the
            # window alone does not give.
            keep.append((r.peptide, r.bact_core, r.human_uniprot, w, int(r.human_pos),
                         st + 1, r.core_offset, r.register, r.entropy, r.max_run,
                         r.core_entropy, r.core_max_run))
    N = pd.DataFrame(keep, columns=["peptide", "bact_core", "human_uniprot",
                                    "human_window", "human_pos", "human_start",
                                    "core_offset", "register",
                                    "entropy", "max_run", "core_entropy",
                                    "core_max_run"])
    print(f"  with a valid human window: {N.peptide.nunique():,} peptides / "
          f"{len(N):,} matches", file=sys.stderr)

    ckpts = sorted(glob.glob(os.path.join(args.seed_model_dir, "model_cnn9_seed*.pt")))
    models = []
    for c in ckpts:
        # weights_only=False: the repo's own shipped checkpoint, not untrusted
        # input. torch 2.6 flipped this default to True.
        ck = torch.load(c, map_location="cpu", weights_only=False)
        m = Net(ck["head"]).to(dev)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append((m, torch.from_numpy(ck["mu"]).to(dev),
                       torch.from_numpy(ck["sd"]).to(dev)))
    # ESM-2 via the one pinned loader (mimiq/esm2.py): revision
    # 08e4846e537177426273712802403f7ba8261b6c, file digests verified.
    tok, esm = esm2.load(device=dev)

    print("scoring null bacterial peptides...", file=sys.stderr)
    Sb = score_peptides(N.peptide.tolist(), models, tok, esm, dev)
    print("scoring null human windows...", file=sys.stderr)
    Sh = score_peptides(N.human_window.tolist(), models, tok, esm, dev)
    N["dq"] = N.peptide.map(Sb)
    N["human_dq"] = N.human_window.map(Sh)
    N.to_csv(os.path.join(args.outdir, "null_hits_scored.csv"), index=False)

    H = pd.read_csv(args.hits_csv)
    T = args.threshold

    # If the input is already gated on dq, the bacterial gate drops nothing from the
    # observed arm but ~70% of the null, which inflates the both-sides ratio by how
    # the file was built. Detect that and report the human-side tier instead.
    prefiltered = bool(len(H)) and float(H.dq.min()) >= T
    # Both units at every tier: a peptide contributes one row per register, so a
    # match count is not a peptide count.
    mh = H.human_dq >= T
    mn = N.human_dq >= T
    mhb = (H.dq >= T) & (H.human_dq >= T)
    mnb = (N.dq >= T) & (N.human_dq >= T)
    obs_h, null_h = int(mh.sum()), int(mn.sum())
    obs_both, null_both = int(mhb.sum()), int(mnb.sum())
    obs_h_p = int(H.loc[mh, "peptide"].nunique())
    null_h_p = int(N.loc[mn, "peptide"].nunique())
    obs_both_p = int(H.loc[mhb, "peptide"].nunique())
    null_both_p = int(N.loc[mnb, "peptide"].nunique())
    obs_raw_p, null_raw_p = int(H.peptide.nunique()), int(N.peptide.nunique())
    if prefiltered:
        print(f"\n  NOTE: candidate table is pre-filtered (min observed dq = "
              f"{H.dq.min():.2f} >= {T:.0f}). The bacterial-side gate is vacuous on "
              f"the observed arm, so BOTH-sides is NOT reported as a chance control; "
              f"the human-side tier is the headline.", file=sys.stderr)

    print("\n" + "=" * 88, file=sys.stderr)
    print(f"CHANCE CONTROL ON THE BOTH-SIDES-PRESENTABLE TIER (threshold {T:.0f})",
          file=sys.stderr)
    print("=" * 88, file=sys.stderr)
    print("  every tier is given twice: PEPTIDES then MATCHES.", file=sys.stderr)
    print(f"  raw hits   PEPTIDES observed {obs_raw_p:>7,}   null {null_raw_p:>7,}   "
          f"{obs_raw_p/max(1,null_raw_p):.2f}x", file=sys.stderr)
    print(f"  raw hits   MATCHES  observed {len(H):>7,}   null {len(N):>7,}   "
          f"{len(H)/max(1,len(N)):.2f}x", file=sys.stderr)
    print(f"  human>={T:.0f}  PEPTIDES observed {obs_h_p:>7,}   null {null_h_p:>7,}   "
          f"{obs_h_p/max(1,null_h_p):.2f}x", file=sys.stderr)
    print(f"  human>={T:.0f}  MATCHES  observed {obs_h:>7,}   null {null_h:>7,}   "
          f"{obs_h/max(1,null_h):.2f}x", file=sys.stderr)
    if prefiltered:
        print(f"  both>={T:.0f}   PEPTIDES observed {obs_both_p:>7,}   null {null_both_p:>7,}   "
              f"(NOT a chance control on a pre-filtered input -- see note above)",
              file=sys.stderr)
        print(f"  both>={T:.0f}   MATCHES  observed {obs_both:>7,}   null {null_both:>7,}   "
              f"(NOT a chance control on a pre-filtered input -- see note above)",
              file=sys.stderr)
    else:
        print(f"  both>={T:.0f}   PEPTIDES observed {obs_both_p:>7,}   null {null_both_p:>7,}   "
              f"{obs_both_p/max(1,null_both_p):.2f}x", file=sys.stderr)
        print(f"  both>={T:.0f}   MATCHES  observed {obs_both:>7,}   null {null_both:>7,}   "
              f"{obs_both/max(1,null_both):.2f}x", file=sys.stderr)
    rows = []
    for unit, o_raw, n_raw, o_h, n_h, o_b, n_b in (
            ("peptides", obs_raw_p, null_raw_p, obs_h_p, null_h_p, obs_both_p, null_both_p),
            ("matches", len(H), len(N), obs_h, null_h, obs_both, null_both)):
        rows += [{"unit": unit, "tier": "raw", "observed": o_raw, "null": n_raw,
                  "ratio": o_raw / max(1, n_raw), "chance_controlled": True},
                 {"unit": unit, "tier": f"human>={T:.0f}", "observed": o_h,
                  "null": n_h, "ratio": o_h / max(1, n_h),
                  "chance_controlled": True},
                 {"unit": unit, "tier": f"both>={T:.0f}", "observed": o_b,
                  "null": n_b,
                  "ratio": (float("nan") if prefiltered else o_b / max(1, n_b)),
                  "chance_controlled": not prefiltered}]
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "null_comparison.csv"),
                              index=False)

    # Background is the proteins matched by ANY candidate, not the whole proteome:
    # that holds conservation roughly fixed.
    fg = sorted(set(H[(H.dq >= T) & (H.human_dq >= T)].human_uniprot))
    bg = sorted(set(H.human_uniprot))
    print(f"\n  foreground: {len(fg):,} both-presentable human proteins "
          f"(from {obs_both_p:,} peptides / {obs_both:,} matches)", file=sys.stderr)
    print(f"\nannotating {len(bg):,} matched human proteins...", file=sys.stderr)
    ann = fetch_annotations(bg)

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
        if n < 5 or k < 3:
            continue
        rows.append({"term": t, "k": k, "n_bg": n, "expected": round(Nn * n / M, 2),
                     "fold": round((k / Nn) / (n / M), 2),
                     "p": hypergeom_sf(k, M, n, Nn),
                     "genes": ",".join(sorted(ann[a].get("gene") or a for a in s))})
    E = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    if len(E):
        m_ = len(E)
        q = E.p.values * m_ / (np.arange(m_) + 1)
        E["q"] = np.minimum(1.0, np.minimum.accumulate(q[::-1])[::-1])
    E.to_csv(os.path.join(args.outdir, "pathway_enrichment.csv"), index=False)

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
        print("  Among human proteins already sharing a 9-mer with gut bacteria,",
              file=sys.stderr)
        print("  those whose match is presentable on both sides are functionally",
              file=sys.stderr)
        print("  ordinary -- no pathway is over-represented.", file=sys.stderr)
        if len(E):
            print("\n  (nominally strongest, uncorrected:)", file=sys.stderr)
            for _, r in E.head(10).iterrows():
                print(f"    {r.term[:58]:<58} {r.k:>3}/{r.n_bg:<5} fold {r.fold:>5.1f} "
                      f"p={r.p:.1e}", file=sys.stderr)
    print(f"\nwrote {args.outdir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
