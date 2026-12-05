#!/usr/bin/env python3
"""Score the allotype-resolved model against the composition and length floors.

Produces: Figure 3D -- the paired within-peptide DQ2.5-vs-DQ8 AUC of the
    allotype-resolved model against the composition-only and length-only
    floors, each with a cluster-bootstrap 95% CI over 9-mer-core families;
    the log-ratio (ILR) sensitivity analysis reported alongside it; the
    fold-assignment lottery quoted for the composition floor; and the Kish
    effective family count.
Inputs:  reference/eval_paired_scores.csv   the paired evaluation frame,
                                            553 held-out peptides with family ids
Outputs: $MIMIQ_RESULTS (default <repo>/results/)
             paired_floors.json             AUCs, CIs, margins, permutation p,
                                            the ILR sensitivity and the lottery
Run:     mimiq paired-floors
Side effects: writes one file into $MIMIQ_RESULTS and creates that directory if
absent. No network, no model loading, no retraining: the model's ensemble
scores are read from the input frame as they stand.

WHY THE FOLD ASSIGNMENT IS IMPLEMENTED HERE AND NOT IMPORTED
------------------------------------------------------------
The composition floor is an out-of-fold quantity, so its value depends on which
families land in which fold. This file previously called
`sklearn.model_selection.GroupKFold`, whose shuffle=False algorithm deals
families largest-first into the lightest fold so far. 287 of the 293 families
share a size with at least one other family (247 are singletons), so almost the
whole ordering is ties, and the tie order comes from an `argsort` whose sort
kind sklearn changed between releases:

    scikit-learn 1.6.1   np.argsort(n_samples_per_group)[::-1]
    scikit-learn 1.9.0   np.argsort(n_samples_per_group, kind="stable")[::-1]

That single word moves this floor from 0.6267338803 to 0.5765543145 with no
other change anywhere. The algorithm is reproduced below with the sort kind
named explicitly, so the fold assignment is a property of this repository
rather than of whichever scikit-learn a reader happens to install. Verified
identical to ten decimal places under scikit-learn 1.6.1 and 1.9.0 and under
numpy 2.5.1 and 2.5.5.

THIS TIE-BREAK IS ONE OF MANY EQUALLY VALID ASSIGNMENTS
-------------------------------------------------------
Nothing makes the quicksort order correct. It is the order that happened to run,
and every other order that deals families largest-first is just as defensible.
`fold_lottery()` measures that freedom directly: 200 assignments drawn by
breaking the size ties at random give the composition floor a mean of 0.5863,
sd 0.0281 and a range of [0.5156, 0.6593]. The published 0.6267338803 is a
+1.44 sd draw from that distribution. Read the floor as a point from a spread
that wide, not as a constant; the manuscript reports the spread for this reason.
`FOLD_MD5` pins the assignment so that a future numpy whose introsort differs
fails loudly here instead of quietly changing the published number.

Three subsets are reported. ALL553 is the figure's. 463 drops the 90 synthetic
single-substitution variants of family 197 and keeps the parent; 462 drops all
91 members. The two floors are REFITTED per subset, which is required -- the
composition floor is out-of-fold within the subset, so it cannot be carried
over from a different row set.

The machinery is reproduced from the benchmark code rather than imported, so
this file is self-contained:
  NBOOT = 2000                              bench_v8.py:34
  cluster_boot_ci                           bench_v8.py:66-80  (rng.integers, as there)
  cluster_paired                            bench_v8.py:83-104
  comp_oof                                  bench_v8.py:155-179
  comp_features / AAs                       allotype_similarity_baselines.py:379-384, :93
  the paired scores d and the length floor  bench_v8.py:304 and :311

The cluster PERMUTATION is not in bench_v8.py; it is added here as a
family-level sign-flip: for each family independently, swap the two score
vectors for all of its members with probability 1/2, then recompute the AUC
difference. Two-sided p is the share of permutations with
|delta| >= |delta_observed|.
"""
import collections
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..paths import REFERENCE, RESULTS

NBOOT = 2000          # bench_v8.py:34
NPERM = 10000
NLOTTERY = 200        # fold assignments drawn in fold_lottery()
NSPLITS = 5
SEED = 0
PARENT = "EKKYFAATQFEPLAA"
FAM197 = 197
AAs = list("ACDEFGHIKLMNPQRSTVWY")        # allotype_similarity_baselines.py:93
ILR_PSEUDO = 0.5     # counts added before the log, so an absent residue is finite

#: md5 of the published fold vector per subset. See the module docstring: these
#: pin an arbitrary-but-recorded tie-break, they do not certify it is correct.
FOLD_MD5 = {
    "ALL553": "510c64f27d0433915d6fca61f52628b2",
    "463 (minus the 90 variants, parent kept)": "b88c8e6da5314a9fd7b220f4dc08795f",
    "462 (minus all 91 of family 197)": "2d73450a8c9a54120bb86e49bcf17c65",
}


def comp_features(df):                     # allotype_similarity_baselines.py:379-384
    X = df.copy()
    X["plen"] = X.peptide.str.len()
    for x in AAs:
        X[x] = X.peptide.str.count(x) / X["plen"]
    return X, AAs + ["plen"]


def _helmert(d):
    """Orthonormal basis of the sum-zero subspace of R^d, shape (d-1, d)."""
    H = np.zeros((d - 1, d))
    for i in range(1, d):
        H[i - 1, :i] = 1.0 / i
        H[i - 1, i] = -1.0
        H[i - 1] *= np.sqrt(i / (i + 1.0))
    return H


def ilr(F, plen, pseudo=ILR_PSEUDO):
    """Isometric log-ratio coordinates of the 20 amino-acid fractions.

    The 20 fractions sum to 1 by construction, so they are perfectly collinear
    with an intercept: the design matrix is rank 20 of 21 and its condition
    number is 1.7e16. A centred log-ratio does not fix this -- its rows sum to
    zero, leaving rank 19 of 20. The ILR maps the composition onto 19
    orthonormal coordinates that are exactly identified (condition number 8.05),
    chooses no reference residue, and so carries no arbitrary decision.

    This is the SENSITIVITY analysis, not the primary result. The manuscript
    reports the published composition floor as primary and this alongside it.
    """
    C = F * plen[:, None] + pseudo
    C = C / C.sum(axis=1, keepdims=True)
    L = np.log(C)
    return (L - L.mean(axis=1, keepdims=True)) @ _helmert(F.shape[1]).T


def aa_fractions(peps):
    """The 20 amino-acid fractions and the peptide lengths, as a float matrix."""
    plen = np.array([float(len(p)) for p in peps])
    F = np.column_stack([[p.count(a) for p in peps] for a in AAs]).astype(float)
    return F / plen[:, None], plen


def greedy_group_folds(groups, n_splits, order):
    """GroupKFold's shuffle=False algorithm: deal families largest-first.

    `order` is the family visiting order -- indices into np.unique(groups).
    Each family in turn goes to whichever fold currently holds the fewest
    peptides, so no family is ever split across folds. Reproduced from
    sklearn.model_selection.GroupKFold._iter_test_indices; the only thing that
    differs between sklearn versions is how `order` breaks size ties, which is
    why `order` is a parameter here rather than computed inside.
    """
    uniq, gidx = np.unique(groups, return_inverse=True)
    per_group = np.bincount(gidx)
    per_fold = np.zeros(n_splits)
    g2f = np.zeros(len(uniq), dtype=int)
    for gi in order:
        lightest = int(np.argmin(per_fold))
        per_fold[lightest] += per_group[gi]
        g2f[gi] = lightest
    return g2f[gidx]


def published_fold_order(groups):
    """The visiting order that produced the published floor.

    `kind="quicksort"` is named explicitly because it is load-bearing: it is
    what scikit-learn 1.6.1 used by default, and it is the arbitrary tie order
    the published run drew. Do not "modernise" this to kind="stable" -- that is
    a different, equally valid draw, and it moves the floor by -0.05.
    """
    uniq, gidx = np.unique(groups, return_inverse=True)
    return np.argsort(np.bincount(gidx), kind="quicksort")[::-1]


def fold_vector(groups, subset=None, n_splits=NSPLITS):
    """The published fold assignment, checked against its recorded fingerprint."""
    folds = greedy_group_folds(groups, n_splits, published_fold_order(groups))
    straddle = [u for u in np.unique(groups) if len(set(folds[groups == u])) > 1]
    assert not straddle, f"{len(straddle)} families straddle a fold"
    got = hashlib.md5(np.ascontiguousarray(folds, dtype=np.int64).tobytes()).hexdigest()
    if subset in FOLD_MD5 and got != FOLD_MD5[subset]:
        raise AssertionError(
            f"fold assignment for {subset!r} is {got}, recorded "
            f"{FOLD_MD5[subset]}. The greedy algorithm or numpy's introsort tie "
            f"order has changed, so the composition floor below is NOT the "
            f"published one. See fold_lottery() for how far it can move.")
    return folds, got


def oof_scores(M, y, folds, fit_intercept=True, n_splits=NSPLITS):
    """Out-of-fold positive-class probability, one logistic fit per fold."""
    oof = np.full(len(y), np.nan)
    for k in range(n_splits):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        clf = LogisticRegression(max_iter=5000, fit_intercept=fit_intercept)
        clf.fit(M[tr], y[tr])
        oof[te] = clf.predict_proba(M[te])[:, 1]
    assert np.isfinite(oof).all()
    return oof


def cond(M, intercept=True):
    """Condition number of the design matrix, with or without an intercept."""
    D = np.c_[np.ones(len(M)), M] if intercept else M
    s = np.linalg.svd(D, compute_uv=False)
    return float(s[0] / s[-1])


def fold_lottery(M, y, groups, n_draws=NLOTTERY, n_splits=NSPLITS, fit_intercept=True):
    """The spread of the floor over tie-breaks an unstable sort could produce.

    Families are still dealt largest-first -- that part of the algorithm is not
    in question. What varies is the order among families of EQUAL size, which is
    exactly the freedom `argsort` leaves undefined. Each draw is therefore a
    fold assignment the published code could legitimately have produced.
    """
    uniq, gidx = np.unique(groups, return_inverse=True)
    per_group = np.bincount(gidx)
    vals = np.empty(n_draws)
    for rep in range(n_draws):
        rng = np.random.default_rng(rep)
        order = np.lexsort((rng.permutation(len(uniq)), -per_group))
        folds = greedy_group_folds(groups, n_splits, order)
        vals[rep] = roc_auc_score(y, oof_scores(M, y, folds, fit_intercept, n_splits))
    return {"n_draws": int(n_draws), "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)), "min": float(vals.min()),
            "max": float(vals.max()), "values": [float(v) for v in vals]}


def cluster_boot_ci(y, s, groups, metric=roc_auc_score, nboot=NBOOT, seed=SEED):
    """bench_v8.py:66-80, verbatim in behaviour including rng.integers."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    members = {u: np.flatnonzero(g == u) for u in uniq}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[uniq[j]] for j in pick])
        if y[ix].min() != y[ix].max():
            bs.append(metric(y[ix], s[ix]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"value": float(metric(y, s)), "lo": float(lo), "hi": float(hi),
            "nboot_used": len(bs)}


def cluster_paired(s1, s2, y, groups, metric=roc_auc_score, nboot=NBOOT, seed=SEED):
    """bench_v8.py:83-104, verbatim in behaviour."""
    y = np.asarray(y, int)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    members = {u: np.flatnonzero(g == u) for u in uniq}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(nboot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[uniq[j]] for j in pick])
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        d.append(metric(yy, s1[ix]) - metric(yy, s2[ix]))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return {"diff_obs": float(metric(y, s1) - metric(y, s2)),
            "diff_mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "p_bootstrap": p, "n": len(d), "n_clusters": len(uniq)}


def cluster_perm(s1, s2, y, groups, metric=roc_auc_score, nperm=NPERM, seed=SEED):
    """Family-level sign-flip permutation on the metric difference."""
    y = np.asarray(y, int)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    members = [np.flatnonzero(g == u) for u in uniq]
    obs = metric(y, s1) - metric(y, s2)
    rng = np.random.default_rng(seed)
    null = np.empty(nperm)
    for t in range(nperm):
        a, b = s1.copy(), s2.copy()
        flip = rng.random(len(uniq)) < 0.5
        for ix, f in zip(members, flip):
            if f:
                a[ix], b[ix] = s2[ix], s1[ix]
        null[t] = metric(y, a) - metric(y, b)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return {"observed": float(obs), "nperm": nperm, "n_clusters": len(uniq),
            "p_permutation_two_sided": p,
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1))}


def kish(sizes):
    """Kish effective sample size: how many independent families 553 peptides
    are worth once one family contributes 91 of them."""
    s = np.asarray(list(sizes), float)
    return float(s.sum() ** 2 / (s ** 2).sum())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    E = pd.read_csv(f"{REFERENCE}/eval_paired_scores.csv")
    E["peptide"] = E.peptide.astype(str)
    assert len(E) == 553 and E.peptide.is_unique
    is197 = (E.family.values == FAM197)
    assert int(is197.sum()) == 91
    assert PARENT in set(E.peptide[is197])

    MASKS = {
        "ALL553": np.ones(len(E), bool),
        "463 (minus the 90 variants, parent kept)": ~(is197 & (E.peptide.values != PARENT)),
        "462 (minus all 91 of family 197)": ~is197,
    }
    RES = {}
    for name, m in MASKS.items():
        S = E[m].reset_index(drop=True)
        y = S.y_dq8_only.values.astype(int)
        g = S.family.values
        peps = list(S.peptide)
        model = S.d_A_groove.values.astype(float)            # bench_v8.py:304
        F, plen = aa_fractions(peps)
        folds, fold_md5 = fold_vector(g, subset=name)
        comp = oof_scores(F, y, folds)                       # bench_v8.py:310
        ILR = ilr(F, plen)
        comp_ilr = oof_scores(ILR, y, folds)
        length = plen.copy()                                 # bench_v8.py:311
        sz = collections.Counter(g)
        r = {"n": int(m.sum()), "families": len(sz), "largest_family": max(sz.values()),
             "kish_n_eff": kish(sz.values()),
             "n_dq25_only": int((y == 0).sum()), "n_dq8_only": int(y.sum()),
             "fold_assignment": {
                 "n_splits": NSPLITS, "md5": fold_md5,
                 "sizes": np.bincount(folds, minlength=NSPLITS).tolist(),
                 "tie_break": "argsort kind=quicksort, descending by family size",
                 "note": ("one of many equally valid assignments; see "
                          "fold_lottery for the spread over the others")},
             "conditioning": {"composition_20aa_with_intercept": cond(F, True),
                              "ilr_19coord_with_intercept": cond(ILR, True)},
             "auc": {}, "margin": {}}
        for tag, s in (("Model A groove d", model),
                       ("composition (20 aa) floor", comp),
                       ("length-only floor", length),
                       ("composition ILR floor (sensitivity)", comp_ilr)):
            r["auc"][tag] = cluster_boot_ci(y, s, g)
        for tag, s in (("over composition floor", comp),
                       ("over length floor", length),
                       ("over composition ILR floor (sensitivity)", comp_ilr)):
            r["margin"][tag] = {**cluster_paired(model, s, y, g),
                                **cluster_perm(model, s, y, g)}
        if name == "ALL553":
            r["fold_lottery"] = {
                "composition (20 aa) floor": fold_lottery(F, y, g),
                "composition ILR floor (sensitivity)": fold_lottery(ILR, y, g)}
        RES[name] = r

        print(f"\n{name}")
        print(f"  n={r['n']}  families={r['families']}  largest={r['largest_family']}  "
              f"Kish={r['kish_n_eff']:.4f}  DQ2.5-only={r['n_dq25_only']}  "
              f"DQ8-only={r['n_dq8_only']}")
        print(f"  folds {r['fold_assignment']['sizes']}  md5 {fold_md5[:16]}  "
              f"cond: 20aa {r['conditioning']['composition_20aa_with_intercept']:.3g}, "
              f"ILR {r['conditioning']['ilr_19coord_with_intercept']:.3g}")
        for tag, a in r["auc"].items():
            print(f"  {tag:<38} {a['value']:.10f}  [{a['lo']:.4f}, {a['hi']:.4f}]  "
                  f"(nboot {a['nboot_used']})")
        for tag, mg in r["margin"].items():
            print(f"  {tag:<38} {mg['diff_obs']:+.10f}  "
                  f"[{mg['lo']:+.4f}, {mg['hi']:+.4f}]  "
                  f"p_boot {mg['p_bootstrap']:.4f}  p_perm {mg['p_permutation_two_sided']:.4f}")
        if "fold_lottery" in r:
            for tag, L in r["fold_lottery"].items():
                z = (r["auc"][tag]["value"] - L["mean"]) / L["sd"]
                print(f"  lottery {tag:<30} mean {L['mean']:.4f}  sd {L['sd']:.4f}  "
                      f"range [{L['min']:.4f}, {L['max']:.4f}]  "
                      f"({L['n_draws']} draws; published is {z:+.2f} sd)")

    assert RES["463 (minus the 90 variants, parent kept)"]["n"] == 463
    assert RES["462 (minus all 91 of family 197)"]["n"] == 462

    EXPECT = {"Model A groove d": "0.7602220685",
              "composition (20 aa) floor": "0.6267338803",
              "length-only floor": "0.5322559388"}
    print()
    ok = True
    for tag, want in EXPECT.items():
        got = f"{RES['ALL553']['auc'][tag]['value']:.10f}"
        ok &= (got == want)
        print(f"HANDSHAKE {tag:<28} {got}  (recorded {want}) -> "
              f"{'MATCH' if got == want else 'MISMATCH'}")
    if not ok:
        print("At least one published value did not reproduce.", file=sys.stderr)

    OUT = os.path.join(RESULTS, "paired_floors.json")
    json.dump(RES, open(OUT, "w"), indent=1, sort_keys=True)
    print("wrote", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
