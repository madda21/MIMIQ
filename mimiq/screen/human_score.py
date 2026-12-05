#!/usr/bin/env python3
r"""Stage 7 of the screen: score the matched human window with Model 2, so the
human side carries a presentation score too. Needs ESM-2 650M.

Usage:
    mimiq human-score HITS_CSV HUMAN_FASTA SEED_MODEL_DIR OUTPUT_CSV [options]

    --max-run N      drop hits whose bacterial peptide has a homopolymer
                     run longer than this (default 3)
    --esm-dir PATH   verified local ESM-2 snapshot, else $MIMIQ_ESM2_DIR,
                     else the pinned revision is fetched from the hub
    --batch-size N   windows per forward pass (default 256)

Example:
    mimiq human-score out/match/proteome_mimicry_hits.csv demo_human.fasta \
        models/presentation out/hits_with_human_dq.csv \
        --max-run 3 --batch-size 64

HITS_CSV is stage 6's proteome_mimicry_hits.csv: it needs peptide, dq,
human_uniprot and human_pos. max_run and register are recomputed if absent.
HUMAN_FASTA must be the same proteome stage 6 matched against, since
human_pos indexes into it.

OUTPUT_CSV is the input's columns plus human_window, human_start and
human_dq, sorted by dq descending. Rows whose human window could not be
rebuilt are dropped, so the output can be shorter than the input.
--max-run filters on homopolymer run rather than entropy, which cannot
separate an artefactual poly-alanine match from a real alanine-rich epitope.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch


from ..presentation.model import Net, MAX_LEN
from .. import esm2

PEP_LEN = 15
VALID = set("ACDEFGHIKLMNPQRSTVWY")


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hits_csv")
    ap.add_argument("human_fasta")
    ap.add_argument("seed_model_dir")
    ap.add_argument("output_csv")
    ap.add_argument("--max-run", type=int, default=3,
                    help="drop hits whose bacterial peptide has a homopolymer run > this")
    ap.add_argument("--esm-dir", default=None,
                    help="verified local ESM-2 snapshot directory (see "
                         "scripts/download_esm2.sh). Defaults to $MIMIQ_ESM2_DIR; "
                         "without either, the pinned revision is fetched from the hub.")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    H = pd.read_csv(args.hits_csv)
    n0_m, n0_p = len(H), int(H.peptide.nunique())
    if "max_run" in H.columns:
        print("max_run read from the hits file (computed in the scan; not recomputed)",
              file=sys.stderr)
    else:
        H["max_run"] = H.peptide.astype(str).map(maxrun)
        print("max_run COMPUTED here: the hits file carries no max_run column, so it "
              "predates the exhaustive scan", file=sys.stderr)
    if "register" not in H.columns:
        print("NOTE: no register column -- this hits file is one row per peptide, so "
              "the two unit counts below will coincide", file=sys.stderr)
    H = H[H.max_run <= args.max_run].reset_index(drop=True)
    print(f"hits in            : {n0_p:,} peptides / {n0_m:,} matches", file=sys.stderr)
    print(f"after run filter <= {args.max_run}: {H.peptide.nunique():,} peptides / "
          f"{len(H):,} matches", file=sys.stderr)

    seqs = {a: s.upper() for a, s in read_fasta(args.human_fasta)}
    print(f"human proteins: {len(seqs):,}", file=sys.stderr)

    # 15-mer window of the human protein containing the matched 9-mer core,
    # centred on it where the protein allows
    rows = []
    for r in H.itertuples():
        s = seqs.get(r.human_uniprot)
        if not s:
            continue
        p0 = int(r.human_pos) - 1
        start = max(0, min(p0 - 3, len(s) - PEP_LEN))
        w = s[start:start + PEP_LEN]
        if len(w) != PEP_LEN or not set(w) <= VALID:
            continue
        rows.append({"idx": r.Index, "human_window": w, "human_start": start + 1})
    W = pd.DataFrame(rows)
    _wp = int(H.loc[H.index.isin(W["idx"]), "peptide"].nunique()) if len(W) else 0
    print(f"human windows to score: {_wp:,} peptides / {len(W):,} matches "
          f"({W.human_window.nunique():,} distinct windows)", file=sys.stderr)

    uniq = W.human_window.unique().tolist()
    ckpts = sorted(glob.glob(os.path.join(args.seed_model_dir, "model_cnn9_seed*.pt")))
    models = []
    for c in ckpts:
        # weights_only=False: the repo's own shipped checkpoint, not untrusted
        # input. torch 2.6 flipped this default to True.
        ckp = torch.load(c, map_location="cpu", weights_only=False)
        m = Net(ckp["head"]).to(dev)
        m.load_state_dict(ckp["state_dict"])
        m.eval()
        models.append((m, torch.from_numpy(ckp["mu"]).to(dev),
                       torch.from_numpy(ckp["sd"]).to(dev)))
    # ESM-2 via the one pinned loader (mimiq/esm2.py): revision
    # 08e4846e537177426273712802403f7ba8261b6c, file digests verified.
    tok, esm = esm2.load(device=dev, local_dir=args.esm_dir)

    logits = np.zeros((len(models), len(uniq)), np.float32)
    for i in range(0, len(uniq), args.batch_size):
        b = uniq[i:i + args.batch_size]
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
                logits[k, i:i + B] = m((pad - mu) / sd, mask).cpu().numpy()
        if i and (i // args.batch_size) % 40 == 0:
            print(f"  {i:,}/{len(uniq):,}", file=sys.stderr)

    S = dict(zip(uniq, logits.mean(axis=0)))
    W["human_dq"] = W.human_window.map(S)
    out = H.join(W.set_index("idx")[["human_window", "human_start", "human_dq"]])
    out = out.dropna(subset=["human_dq"]).sort_values("dq", ascending=False)
    out.to_csv(args.output_csv, index=False)

    print("\n" + "=" * 92, file=sys.stderr)
    print("MIMICRY WITH THE PRESENTATION CONSTRAINT RESTORED", file=sys.stderr)
    print("=" * 92, file=sys.stderr)
    q = np.percentile(out.human_dq, [50, 90, 99])
    print(f"  scored: {out.peptide.nunique():,} peptides / {len(out):,} matches",
          file=sys.stderr)
    print(f"  human-side DQ logit: median {q[0]:.2f} | p90 {q[1]:.2f} | p99 {q[2]:.2f}",
          file=sys.stderr)
    print("  every tier below is given in BOTH units.", file=sys.stderr)
    for t in (0, 20, 39):
        mh = out.human_dq >= t
        mb = mh & (out.dq >= t)
        nm, np_ = int(mh.sum()), int(out.loc[mh, "peptide"].nunique())
        bm, bp = int(mb.sum()), int(out.loc[mb, "peptide"].nunique())
        print(f"  human side DQ >= {t:>2}: {np_:>7,} peptides / {nm:>7,} matches "
              f"({100*nm/len(out):5.1f}% of matches) | BOTH sides >= {t}: "
              f"{bp:,} peptides / {bm:,} matches", file=sys.stderr)
    best = out[(out.human_dq >= 20) & (out.dq >= 20)].head(20)
    print("\n  TOP CANDIDATES -- both sides predicted presentable", file=sys.stderr)
    cols = [c for c in ("peptide", "dq", "bact_core", "human_uniprot",
                        "human_window", "human_dq", "n_strains") if c in best.columns]
    print(best[cols].to_string(index=False), file=sys.stderr)
    print(f"\nwrote {args.output_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
