#!/usr/bin/env python3
"""Score peptides with the allotype model
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import torch

from .. import esm2
from ..paths import DATA, MODELS_ALLOTYPE, REFERENCE, REPO_ROOT, RESULTS

V8DATA = REFERENCE
V8MODELS = MODELS_ALLOTYPE
RUN = DATA

SEEDS = [20261006, 20261007, 20261008]
VARIANTS = ["A_groove"]
ARMS = ["DQ2.5", "DQ8"]

PSEUDO = {"DQ2.5": "YNYHQRXFATVLHSLYFGLSSFAIRKARVHLETT",
          "DQ8": "YNYHERRFATVLHIVYFGLTYYAVRTETVHLETT"}

T500 = 0.4256251898

MD5 = {           # every entry is a file this repository ships
    f"{V8MODELS}/A_groove_s20261006.pt": "4335c1cebec40e3df572b15fef54f645",
    f"{V8MODELS}/A_groove_s20261007.pt": "f986b98fad56e792c88d27454e6ec6f3",
    f"{V8MODELS}/A_groove_s20261008.pt": "9f4b19b1e6caa0212d0d24fa3bb6e890",
    f"{V8DATA}/groove_esm2_mean.npy": "6ae333cfee94dc5604554180b1fc49d1",
    f"{V8DATA}/heldout_ba.csv": "c3c93b75f4882827a415cb0b28ea257d",
    f"{V8DATA}/bg_scores.csv.gz": "76263ec504fdfcd9ed259bb592bc24c1",
}

from .common import MAXLEN, MINLEN, log
from .model import CORE, NREG, TwoBranch
from ..esm2 import EMB_DIM, EMB_MAXLEN

BATCH = 256


def md5file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def md5str(s):
    return hashlib.md5(s.encode()).hexdigest()


def assert_inputs(*paths):
    print("=== input digest assertions ===", flush=True)
    bad = []
    for p in paths:
        want = MD5.get(p)
        if want is None:
            print(f"UNDECLARED {p}")
            bad.append(("undeclared", p, None, None))
            continue
        if not os.path.isfile(p):
            print(f"MISSING    {p}")
            sys.exit(61)
        got = md5file(p)
        ok = got == want
        print(f"{'OK  ' if ok else 'FAIL'} {got}  {os.path.relpath(p, REPO_ROOT)}"
              f"{'' if ok else '  want ' + want}")
        if not ok:
            bad.append(("mismatch", p, got, want))
    if bad:
        print("REFUSING TO CONTINUE: input digest assertion failed")
        sys.exit(60)
    print(flush=True)


def assert_one_length(strings, label):
    """Refuse a scoring call unless every string is the same length.
    """
    ls = sorted({len(s) for s in strings})
    print(f"single-length assertion [{label}]: n={len(strings)} distinct lengths={ls}")
    if len(ls) != 1:
        print(f"REFUSING TO CONTINUE: [{label}] holds {len(ls)} distinct string "
              f"lengths {ls}; a one-length-per-file scorer would mask every row "
              f"to {ls[0]} silently.")
        sys.exit(70)
    return ls[0]


def assert_length_range(strings, label):
    ls = sorted({len(s) for s in strings})
    print(f"length-range assertion [{label}]: n={len(strings)} "
          f"distinct lengths={ls} (min {ls[0]}, max {ls[-1]})")
    bad = [s for s in strings if not (MINLEN <= len(s) <= MAXLEN)]
    if bad:
        print(f"REFUSING TO CONTINUE: [{label}] holds {len(bad)} strings outside "
              f"[{MINLEN},{MAXLEN}], e.g. {bad[0]!r} (len {len(bad[0])})")
        sys.exit(71)
    return ls


def load_esm(dev):
    """ESM-2 650M, from the pinned revision, via the one loader in mimiq.esm2.
    """
    tok, esm = esm2.load(device=dev)
    xid = tok.convert_tokens_to_ids("X")
    log(f"{esm2.provenance()} on {dev}; 'X' token id {xid} "
        f"(unk id {tok.unk_token_id}, is_unk={xid == tok.unk_token_id})")
    return tok, esm


def load_nets(dev, variants=None):
    variants = variants or VARIANTS
    GALL = np.load(f"{V8DATA}/groove_esm2_mean.npy").astype(np.float32)
    nets, gidx = {}, None
    for tag in variants:
        for sd in SEEDS:
            # weights_only=False: the repo's own shipped checkpoint, not untrusted
            # input. torch 2.6 flipped this default to True.
            ck = torch.load(f"{V8MODELS}/{tag}_s{sd}.pt", map_location="cpu",
                            weights_only=False)
            assert ck["groove_enc"] == "esm2mean", ck["groove_enc"]
            assert ck["fuse"] == "pre_pool", ck["fuse"]
            assert int(ck["seed"]) == sd, (ck["seed"], sd)
            assert len(ck["gkeys"]) == len(GALL), (len(ck["gkeys"]), GALL.shape)
            g_of = {k: i for i, k in enumerate(ck["gkeys"])}
            this = {a: g_of[PSEUDO[a]] for a in ARMS}
            if gidx is None:
                gidx = this
            assert this == gidx, f"{tag}/{sd} groove indices differ: {this} vs {gidx}"
            m = TwoBranch(gin=int(ck["gin"]), fuse=ck["fuse"]).to(dev).eval()
            m.load_state_dict(ck["state_dict"])
            mu = torch.tensor(ck["mu"], device=dev, dtype=torch.float32)
            sdv = torch.tensor(ck["sd"], device=dev, dtype=torch.float32)
            Gt = torch.from_numpy((GALL - float(ck["gmu"])) / float(ck["gsd"])).to(dev)
            nets[(tag, sd)] = (m, mu, sdv, Gt)
    log(f"loaded {len(nets)} checkpoints; groove indices {gidx} of {len(GALL)}")
    return nets, gidx


def make_embedder(tok, esm, dev):
    @torch.no_grad()
    def embed(strings):
        X = np.zeros((len(strings), EMB_MAXLEN, EMB_DIM), np.float16)
        L = np.zeros(len(strings), np.int64)
        enc = tok(list(strings), return_tensors="pt", padding=True)
        h = esm(input_ids=enc["input_ids"].to(dev),
                attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
        for k, p in enumerate(strings):
            n = min(len(p), EMB_MAXLEN)
            X[k, :n] = h[k, 1:n + 1, :].float().cpu().numpy().astype(np.float16)
            L[k] = n
        return X, L
    return embed


def make_scorer(nets, gidx, dev):
    @torch.no_grad()
    def score_batch(key, X, lens):
        m, mu, sdv, Gt = nets[key]
        x = (X - mu) / sdv
        ln = lens.to(dev)
        rm = torch.arange(NREG, device=dev)[None, :] <= (ln - CORE)[:, None]
        out = {}
        for a in ARMS:
            g = Gt[torch.full((X.shape[0],), gidx[a], dtype=torch.long, device=dev)]
            out[a] = m(x, rm, g).float().cpu().numpy()
        return out
    return score_batch


def score_strings(strings, tok, esm, nets, gidx, dev, tag_prefix="", batch=BATCH):
    embed = make_embedder(tok, esm, dev)
    score_batch = make_scorer(nets, gidx, dev)
    keys = sorted(nets.keys())
    cols = {f"{t}_s{s}_{a}": np.zeros(len(strings), np.float32)
            for (t, s) in keys for a in ARMS}
    lens_all = np.zeros(len(strings), np.int64)
    for i in range(0, len(strings), batch):
        b = strings[i:i + batch]
        X, L = embed(b)
        lens_all[i:i + len(b)] = L
        Xt = torch.from_numpy(X.astype(np.float32)).to(dev)
        Lt = torch.from_numpy(L)
        for key in keys:
            out = score_batch(key, Xt, Lt)
            for a in ARMS:
                cols[f"{key[0]}_s{key[1]}_{a}"][i:i + len(b)] = out[a]
        if i and (i // batch) % 20 == 0:
            log(f"  scored {i:,}/{len(strings):,}")
    D = pd.DataFrame({f"{tag_prefix}len": lens_all})
    for k, v in cols.items():
        D[f"{tag_prefix}{k}"] = v
    variants = sorted({t for (t, _) in keys})
    for t in variants:
        for a in ARMS:
            D[f"{tag_prefix}ens_{t}_{a}"] = D[
                [f"{tag_prefix}{t}_s{s}_{a}" for s in SEEDS]].mean(axis=1)
        D[f"{tag_prefix}d_{t}"] = (D[f"{tag_prefix}ens_{t}_DQ8"]
                                   - D[f"{tag_prefix}ens_{t}_DQ2.5"])
    return D


def ensemble_selfcheck(D, prefix=""):
    worst = 0.0
    variants = sorted({c.split("ens_")[1].rsplit("_", 1)[0]
                       for c in D.columns if "ens_" in c})
    for t in variants:
        for a in ARMS:
            m = D[[f"{prefix}{t}_s{s}_{a}" for s in SEEDS]].mean(axis=1).values
            worst = max(worst, float(np.abs(m - D[f"{prefix}ens_{t}_{a}"].values).max()))
    print(f"ensemble self-check: max |mean(3 seeds) - ens| = {worst:.3e}")
    assert worst < 1e-5, f"ensemble rule not reproduced: {worst:.3e}"
    return worst


def set_precision(tf32=None):
    if tf32 is None:
        tf32 = os.environ.get("ALLO_TF32", "1") == "1"
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    log(f"precision: cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
        f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn.benchmark={torch.backends.cudnn.benchmark} "
        f"cudnn.deterministic={torch.backends.cudnn.deterministic}")


def device():
    set_precision()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"torch {torch.__version__} device {dev}")
    if dev == "cuda":
        log(f"  {torch.cuda.get_device_name(0)}")
    else:
        log("WARNING: no CUDA device; correct but slow")
    return dev


def manifest_row(path, root, version_string, n_records, count_command):
    """One manifest.tsv row for a produced file."""
    import subprocess
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return "\t".join([
        os.path.relpath(path, root), "PRODUCED_BY_" + os.environ.get(
            "SLURM_JOB_ID", "INTERACTIVE_" + os.path.basename(sys.argv[0])),
        "n/a_not_downloaded", md5file(path), sha, str(os.path.getsize(path)),
        version_string, str(n_records), count_command])


def main():
    """Score peptides with the allotype-resolved model under both DQ arms.

    Reads a CSV with a `peptide` column, writes one row per peptide with the
    per-seed logits, the ensemble mean for DQ2.5 and DQ8, and their difference.
    """
    import argparse
    import json

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("peptides_csv", help="CSV with a 'peptide' column")
    ap.add_argument("output_csv")
    ap.add_argument("--column", default="peptide")
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help="comma-separated checkpoint variants to ensemble")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--tf32", default=None, choices=["on", "off"],
                    help="force TF32 on Ampere and later; default is the "
                         "library setting used by the published runs")
    ap.add_argument("--report-json", default="")
    a = ap.parse_args()

    set_precision(None if a.tf32 is None else (a.tf32 == "on"))
    dev = device()
    D = pd.read_csv(a.peptides_csv)
    if a.column not in D.columns:
        sys.exit(f"FATAL: no column {a.column!r} in {a.peptides_csv}; "
                 f"found {list(D.columns)}")
    peps = [str(x) for x in D[a.column].tolist()]
    assert_length_range(peps, a.column)

    tok, esm = load_esm(dev)
    nets, gidx = load_nets(dev, variants=[v for v in a.variants.split(",") if v])
    R = score_strings(peps, tok, esm, nets, gidx, dev, batch=a.batch)
    ensemble_selfcheck(R)

    carry = [c for c in (a.column, "human_uniprot", "human_pos", "bact_core",
                         "rep", "start", "dq", "human_dq") if c in D.columns]
    R = pd.concat([D[carry].reset_index(drop=True),
                   R.reset_index(drop=True)], axis=1)
    R.to_csv(a.output_csv, index=False)
    log(f"wrote {a.output_csv}: {len(R):,} rows, {len(R.columns)} columns")

    if a.report_json:
        rep = {"n_peptides": len(peps), "variants": a.variants,
               "seeds": SEEDS, "arms": ARMS, "device": str(dev),
               "esm2": esm2.provenance(), "groove_index": gidx,
               "peptide_md5": md5str("\n".join(peps))}
        with open(a.report_json, "w") as fh:
            json.dump(rep, fh, indent=2)
        log(f"wrote {a.report_json}")


if __name__ == "__main__":
    main()
