#!/usr/bin/env python3
"""merges the stage-2 shards into one ranked table, and holds the DQ_MIN threshold the candidate set is cut at."""
import glob, os, sys, time
import numpy as np
import pandas as pd

USAGE = "Usage:  mimiq merge <stage2_dir>"


def main():
    if len(sys.argv) < 2:
        sys.exit(USAGE + "\n\nFATAL: the directory is a required argument, not a default.")
    D = sys.argv[1].rstrip("/")
    if "uhgp_full_prefilter" not in D:
        sys.exit(f"FATAL: refusing to run against {D!r}. This script writes the "
                 f"full-catalogue tier and must not touch the 9% baseline.")
    print(f"[provenance] reading and writing: {D}", file=sys.stderr)

    DQ_MIN = 20.0
    SEEDS = [f"dq_logit_seed{i}" for i in range(1, 6)]
    SHARD_GLOB = f"{D}/shard5_scores/scores_*.csv"
    WINDOWS = f"{D}/top5pct.csv"
    OUT = f"{D}/dq_unique_ranked_full5pct.csv"
    t0 = time.time()

    def log(m):
        print(f"[{time.time()-t0:7.1f}s] {m}", file=sys.stderr, flush=True)

    EXPECT = int(os.environ.get("EXPECT_SHARDS", "64"))
    files = sorted(glob.glob(SHARD_GLOB))
    if not files:
        sys.exit(f"FATAL: no shard scores at {SHARD_GLOB}")
    if len(files) != EXPECT:
        have = {int(f.rsplit("_", 1)[1].split(".")[0]) for f in files}
        missing = sorted(set(range(1, EXPECT + 1)) - have)
        sys.exit(f"FATAL: expected {EXPECT} shard score files, found {len(files)}. "
                 f"Missing shards: {missing}. Rerun those array tasks (the array is "
                 f"idempotent: completed shards are skipped) before merging.")
    log(f"{len(files)} shard score files (expected {EXPECT})")

    peps, dqs, seeds = [], [], []
    for f in files:
        n = 0
        for ch in pd.read_csv(f, usecols=["peptide", "dq_mean_logit"] + SEEDS,
                              dtype={"peptide": str}, chunksize=4_000_000):
            peps.append(ch["peptide"].values.astype("S15"))
            dqs.append(ch["dq_mean_logit"].values.astype("float32"))
            seeds.append(np.column_stack([ch[c].values.astype("float32") for c in SEEDS]))
            n += len(ch)
        log(f"  {f.split('/')[-1]}: {n:,}")

    P = np.concatenate(peps);  del peps
    Q = np.concatenate(dqs);   del dqs
    S = np.vstack(seeds);      del seeds
    log(f"concatenated: {len(P):,} rows")

    _, idx = np.unique(P, return_index=True)
    P, Q, S = P[idx], Q[idx], S[idx]
    del idx
    log(f"unique peptides: {len(P):,}")

    rank = np.zeros(len(P), dtype="float64")
    for j in range(S.shape[1]):
        o = np.argsort(-S[:, j], kind="stable")
        r = np.empty(len(P), dtype="int64"); r[o] = np.arange(len(P))
        rank += r.astype("float64"); del o, r
    rank /= S.shape[1]
    del S
    log("ensemble ranks computed")

    keep = Q >= DQ_MIN
    Pp, Qp, Rp = P[keep], Q[keep], rank[keep]
    log(f"presentable (dq >= {DQ_MIN:.0f}): {len(Pp):,}  ({100*keep.mean():.3f}%)")
    q = np.percentile(Q, [50, 90, 99, 99.9])
    log(f"DQ logit over all scored: median {q[0]:.2f} | p90 {q[1]:.2f} | "
        f"p99 {q[2]:.2f} | p99.9 {q[3]:.2f} | max {Q.max():.1f}")
    np.save(f"{D}/dq_logit_all_full5pct.npy", Q)
    del P, Q, rank, keep

    order = np.argsort(Pp, kind="stable")
    Pp, Qp, Rp = Pp[order], Qp[order], Rp[order]; del order

    log("streaming the 586.1M-window cut for provenance...")
    parts, nrow = [], 0
    for ch in pd.read_csv(WINDOWS,
                          usecols=["peptide", "protein_id", "start", "prefilter_score"],
                          dtype={"peptide": str, "protein_id": str},
                          chunksize=20_000_000):
        b = ch["peptide"].values.astype("S15")
        j = np.searchsorted(Pp, b)
        np.clip(j, 0, len(Pp) - 1, out=j)
        hit = Pp[j] == b
        if hit.any():
            parts.append(ch.loc[hit, ["peptide", "protein_id", "start", "prefilter_score"]])
        nrow += len(ch)
        if nrow % 100_000_000 < 20_000_000:
            log(f"  {nrow:,} windows scanned, {sum(len(p) for p in parts):,} kept")
    W = pd.concat(parts, ignore_index=True); del parts
    log(f"windows belonging to presentable peptides: {len(W):,}")

    g = W.groupby("peptide", sort=False).agg(
            pf=("prefilter_score", "max"), n_strains=("protein_id", "nunique"),
            rep=("protein_id", "first"), start=("start", "first")).reset_index()
    del W
    log(f"provenance rows: {len(g):,}")

    out = pd.DataFrame({"peptide": np.char.decode(Pp, "ascii"),
                        "dq": Qp, "dq_ensemble_rank": Rp})
    out = out.merge(g, on="peptide", how="left")
    out = out.sort_values("dq", ascending=False).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    log(f"wrote {len(out):,} presentable peptides -> {OUT}")
    log(f"distinct proteins represented: {out.rep.nunique():,}")
    print(out.head(15)[["peptide", "dq", "pf", "n_strains", "rep", "start"]]
          .to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()
