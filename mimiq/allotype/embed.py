#!/usr/bin/env python3
"""ESM-2 650M embeddings for both branches of the allotype model.

Peptides: per-residue states, capped at 25, stored fp16, one row per distinct
peptide. Grooves: the 34-residue pseudosequence, mean-pooled.

"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch


from .common import (DATA, EMB_DIM, EMB_MAXLEN, log, md5str, require_stage, write_stage)
from .. import esm2

from ..paths import require_published_workspace

MODEL_ID = "facebook/esm2_t33_650M_UR50D"
BATCH = 256


def main():
    require_published_workspace(
        "mimiq embed-allotype", DATA,
        "computes the ESM-2 embeddings the published allotype model was trained on")
    require_stage("s1_assemble")
    peps = [l.strip() for l in open(f"{DATA}/peptides_to_embed.txt") if l.strip()]
    assert len(peps) == len(set(peps)), "peptides_to_embed.txt has duplicates"
    peps = sorted(peps)
    log(f"peptides to embed: {len(peps):,}  list md5 {md5str(chr(10).join(peps))}")

    G = pd.read_csv(f"{DATA}/grooves.tsv", sep="\t")
    gkeys = sorted(G.pseudo.astype(str).unique())
    assert all(len(s) == 34 for s in gkeys), "a pseudosequence is not 34 residues"
    log(f"groove pseudosequences to embed: {len(gkeys)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        log("WARNING: no CUDA device; this stage will be slow but correct")
   
    tok, esm = esm2.load(device=dev)
    log(f"{MODEL_ID} on {dev}; 'X' token id {tok.convert_tokens_to_ids('X')} "
        f"(unk id {tok.unk_token_id}, is_unk={tok.convert_tokens_to_ids('X') == tok.unk_token_id})")

    
    os.makedirs(DATA, exist_ok=True)
    E = np.lib.format.open_memmap(f"{DATA}/emb.npy", mode="w+", dtype=np.float16,
                                  shape=(len(peps), EMB_MAXLEN, EMB_DIM))
    L = np.zeros(len(peps), dtype=np.int16)
    for i in range(0, len(peps), BATCH):
        b = peps[i:i + BATCH]
        enc = tok(b, return_tensors="pt", padding=True)
        with torch.no_grad():
            h = esm(input_ids=enc["input_ids"].to(dev),
                    attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
        for k, p in enumerate(b):
            n = min(len(p), EMB_MAXLEN)
            E[i + k, :n] = h[k, 1:n + 1, :].float().cpu().numpy().astype(np.float16)
            L[i + k] = n
        if i and (i // BATCH) % 200 == 0:
            log(f"  peptides {i:,}/{len(peps):,}")
    assert (L > 0).all(), "a peptide embedded to zero length"
    E.flush()
    _shape, _nb = E.shape, E.nbytes
    del E                      # close the memmap so the file on disk is final before md5
    np.save(f"{DATA}/lengths.npy", L)
    # mtime=0 so the md5 is a function of the content, not of when it was written.
    pd.DataFrame({"peptide": peps, "row": np.arange(len(peps))}).to_csv(
        f"{DATA}/peptide_index.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})
    log(f"peptide embeddings: {_shape} fp16, {_nb / 1e9:.2f} GB")

    # groove branch
    def embed34(seqs):
        out = np.zeros((len(seqs), 34, EMB_DIM), np.float32)
        for i in range(0, len(seqs), 8):
            b = seqs[i:i + 8]
            enc = tok([" ".join(s) for s in b], return_tensors="pt", padding=True)
            assert enc["input_ids"].shape[1] == 36, enc["input_ids"].shape  # cls+34+eos
            with torch.no_grad():
                h = esm(input_ids=enc["input_ids"].to(dev),
                        attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
            out[i:i + len(b)] = h[:, 1:35, :].float().cpu().numpy()
        return out

    lit = embed34([list(s) for s in gkeys])
    msk = embed34([[("<mask>" if c == "X" else c) for c in s] for s in gkeys])
    np.save(f"{DATA}/groove_esm2_mean.npy", lit.mean(1))
    np.save(f"{DATA}/groove_esm2_flat.npy", lit.reshape(len(gkeys), -1))
    np.save(f"{DATA}/groove_esm2_mask_mean.npy", msk.mean(1))
    with open(f"{DATA}/groove_keys.txt", "w") as fh:
        fh.write("\n".join(gkeys) + "\n")
    nd = len({r.tobytes() for r in lit.mean(1)})
    log(f"groove embeddings: mean {lit.mean(1).shape}, {nd}/{len(gkeys)} distinct vectors")
    assert nd == len(gkeys), "two grooves embedded to the same mean vector"

    xs = [i for i, s in enumerate(gkeys) if "X" in s]
    d_at = float(np.linalg.norm(lit[xs, 6] - msk[xs, 6], axis=1).mean()) if xs else None
    rep = {"model_id": MODEL_ID, "device": dev,
           "n_peptides": len(peps), "peptide_list_md5": md5str("\n".join(peps)),
           "emb_shape": list(_shape), "emb_dtype": "float16",
           "n_grooves": len(gkeys), "groove_list_md5": md5str("\n".join(gkeys)),
           "groove_encoding_used_by_trainer": "esm2mean",
           "grooves_with_X": len(xs),
           "mean_L2_literalX_vs_mask_at_pos7": d_at,
           "frozen": True,
           "ablation_provenance": {
               "file": "analysis/groove_encoding/ablation_results.csv",
               "esm2mean_d_auc": [0.7374, 0.7669, 0.7233],
               "blosum_d_auc": [0.7319, 0.7318, 0.7129],
               "esm2flat_d_auc_seed20261006": 0.6859,
               "jobs": ["27766940", "27766943", "27766945"]}}
    with open(f"{DATA}/s2_embed_report.json", "w") as fh:
        json.dump(rep, fh, indent=1, sort_keys=True)

    write_stage("s2_embed", [f"{DATA}/emb.npy", f"{DATA}/lengths.npy",
                             f"{DATA}/peptide_index.csv.gz",
                             f"{DATA}/groove_esm2_mean.npy",
                             f"{DATA}/groove_esm2_flat.npy",
                             f"{DATA}/groove_esm2_mask_mean.npy",
                             f"{DATA}/groove_keys.txt",
                             f"{DATA}/s2_embed_report.json"])
    print("S2_EMBED_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
