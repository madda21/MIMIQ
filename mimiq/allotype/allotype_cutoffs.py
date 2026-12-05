#!/usr/bin/env python3
"""Set the published allotype cutoffs from the scored background, and sweep them.

Produces: the allotype operating points the paper reports -- the per-arm
    background upper-tail quantiles on the pre-registered grid, the
    ligand-length-matched marginal that is the primary one, and the 8x8
    operating-point sweep with the four-class call at each point. The
    q0.950 / q0.975 / q0.990 cutoffs in the deposit's by_cutoff.csv are three
    points of this grid.
Inputs:  reference/bg_scores.csv.gz          scored background windows
         reference/bg_proteome.csv.gz        the background's source proteins
         reference/t1_background_report.json how the background was built
         reference/heldout_ensemble_A_groove.csv.gz  the held-out ensemble
         reference/heldout_ba.csv            the measured binding truth
Outputs: $MIMIQ_RESULTS (default <repo>/results/)
             background_by_length.csv        per-length quantiles
             operating_point_sweep.csv       the 8x8 sweep
             operating_point_bootstrap.csv   cluster-bootstrap CIs
             both_cell_conjunction.csv       the BOTH-cell diagnosis
             allotype_cutoffs_report.json    every number above, with digests
Run:     mimiq allotype-cutoffs

Side effects: writes five files into $MIMIQ_RESULTS and creates that directory
if absent. Reads nothing outside reference/. No network. Deterministic: the
bootstrap is seeded at BOOT_SEED and the quantile grid is fixed below.

PRE-REGISTERED QUANTILE GRID. Declared in source before any accuracy was
computed from it -- the background was built and scored by earlier stages, and
no four-class metric existed until this file ran:

    QGRID = 0.500 0.750 0.900 0.950 0.975 0.990 0.995 0.999

Thresholds are the background's upper-tail quantiles at those levels, taken
INDEPENDENTLY per arm, and the sweep is the full 8x8 cross product. Nothing is
tuned on the held-out labels: the held-out set only evaluates.

ACCURACY IS NOT THE HEADLINE. always-NEITHER scores 1609/2395 = 0.6718 on this
truth. Every table carries balanced accuracy (mean per-class recall) and
macro-F1 next to it, and the always-NEITHER and always-majority references are
computed, not quoted.

THE BACKGROUND'S LENGTH MARGINAL. The background is 10,000 windows at EVERY
length 13..25, which is not a length distribution anyone would deploy against.
Three marginals are therefore reported, all by reweighting the SAME scored
windows:
  ligand_matched  the 13-25 length distribution of the model's own observed
                  ligands, which is also the distribution its generated
                  unlabelled pool was drawn from -- the primary.
  uniform         equal weight per length, assumption-free.
  heldout_matched the held-out BA set's own length distribution, which makes
                  the background and the evaluation set length-comparable.
Per-length quantiles are reported too, so any other marginal can be derived.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from .common import CORE, MAXLEN, MINLEN, components, log, md5file
from ..paths import REFERENCE, RESULTS

REF = REFERENCE          # every input ships here
OUT = RESULTS            # every output is written here

TAGS = ["A_groove"]      # the one deployed allotype variant
SEEDS = [20261006, 20261007, 20261008]
QGRID = [0.500, 0.750, 0.900, 0.950, 0.975, 0.990, 0.995, 0.999]
CLASSES = ["DQ2.5-leaning", "DQ8-leaning", "BOTH", "NEITHER"]
NBOOT = 500
BOOT_SEED = 20261009


# ------------------------------------------------------------------ small utilities
def wquant(x, w, qs):
    """Weighted quantiles (linear interpolation on the weighted CDF)."""
    o = np.argsort(x, kind="stable")
    xs, ws = np.asarray(x)[o], np.asarray(w, dtype=np.float64)[o]
    c = np.cumsum(ws)
    c = (c - 0.5 * ws) / c[-1]
    return np.interp(np.asarray(qs, dtype=np.float64), c, xs)


def wmean_sd(x, w):
    w = np.asarray(w, float)
    mu = float(np.average(x, weights=w))
    sd = float(np.sqrt(np.average((np.asarray(x) - mu) ** 2, weights=w)))
    return mu, sd


def four_class(s25, s8, t25, t8):
    hi25, hi8 = s25 >= t25, s8 >= t8
    out = np.full(len(s25), "NEITHER", dtype=object)
    out[hi25 & ~hi8] = "DQ2.5-leaning"
    out[hi8 & ~hi25] = "DQ8-leaning"
    out[hi25 & hi8] = "BOTH"
    return out


def metrics(tru, called):
    """accuracy, balanced accuracy (mean per-class recall), macro-F1, per-cell R/P."""
    out = {"accuracy": float((tru == called).mean())}
    recs, f1s = [], []
    for c in CLASSES:
        t, p = tru == c, called == c
        tp = int((t & p).sum())
        rec = tp / t.sum() if t.sum() else float("nan")
        pre = tp / p.sum() if p.sum() else 0.0
        f1 = 0.0 if (rec != rec or (pre + rec) == 0) else 2 * pre * rec / (pre + rec)
        out[f"recall_{c}"] = rec
        out[f"precision_{c}"] = pre
        out[f"f1_{c}"] = f1
        out[f"n_called_{c}"] = int(p.sum())
        out[f"n_true_{c}"] = int(t.sum())
        if t.sum():
            recs.append(rec)
        f1s.append(f1)
    out["balanced_accuracy"] = float(np.mean(recs))
    out["macro_f1"] = float(np.mean(f1s))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    REP = {"slurm_job_id": os.environ.get("SLURM_JOB_ID", "NOT_IN_SLURM"),
           "qgrid": QGRID, "nboot": NBOOT, "boot_seed": BOOT_SEED, "tags": TAGS}

    # ------------------------------------------------------------- truth
    HB = pd.read_csv(f"{REF}/heldout_ba.csv")
    HB["peptide"] = HB.peptide.astype(str)
    HB["is_nonbinder"] = HB.is_nonbinder.astype(bool)
    truth, tgt = {}, {}
    for allo in ("DQ2.5", "DQ8"):
        S = HB[HB.allotype == allo].drop_duplicates("peptide")
        truth[allo] = dict(zip(S.peptide, (~S.is_nonbinder).values))
        tgt[allo] = dict(zip(S.peptide, S.target.values))
    common = sorted(set(truth["DQ2.5"]) & set(truth["DQ8"]))
    cell = {}
    for p in common:
        a, b = truth["DQ2.5"][p], truth["DQ8"][p]
        cell[p] = ("BOTH" if a and b else "NEITHER" if not a and not b
                   else "DQ2.5-leaning" if a else "DQ8-leaning")
    tcounts = pd.Series(cell).value_counts().to_dict()
    log(f"truth on {len(common):,} peptides: {tcounts}")
    REP["truth_counts"] = {k: int(v) for k, v in tcounts.items()}
    REP["always_neither_accuracy"] = tcounts.get("NEITHER", 0) / len(common)
    REP["majority_class"] = max(tcounts, key=tcounts.get)

    # -------------------------------------- the measured-truth BOTH ladder (step 4)
    import math
    ladder = []
    for nM in (5700.0, 2000.0, 500.0, 200.0, 50.0):
        t = 1.0 - math.log(nM) / math.log(50000.0)
        a = np.array([tgt["DQ2.5"][p] >= t for p in common])
        b = np.array([tgt["DQ8"][p] >= t for p in common])
        exp = float(a.mean() * b.mean() * len(common))
        ladder.append({"cut_nM": nM, "target_cut": t, "n": len(common),
                       "DQ2.5_only": int((a & ~b).sum()), "DQ8_only": int((b & ~a).sum()),
                       "BOTH": int((a & b).sum()), "NEITHER": int((~a & ~b).sum()),
                       "P_DQ2.5": float(a.mean()), "P_DQ8": float(b.mean()),
                       "expected_BOTH_if_independent": exp,
                       "excess_over_independence": float((a & b).sum() / exp) if exp else None})
    REP["both_truth_stability_ladder"] = ladder
    for r in ladder:
        log(f"  ladder {r['cut_nM']:>6.0f} nM: BOTH {r['BOTH']:>5} "
            f"(expected {r['expected_BOTH_if_independent']:7.1f}, excess "
            f"{r['excess_over_independence']:.3f}x)  NEITHER {r['NEITHER']}")

    # ---------------------------------------- 9-mer families on the held-out set
    comp = components(common)
    fam = pd.Series({p: comp[p] for p in common})
    sizes = fam.value_counts().values.astype(float)
    kish = float(sizes.sum() ** 2 / (sizes ** 2).sum())
    REP["heldout_families"] = {
        "n_peptides": len(common), "n_families_9mer": int(len(sizes)),
        "largest_family": int(sizes.max()), "median_family": float(np.median(sizes)),
        "kish_effective_n": kish,
        "note": "connected components over shared 9-mer cores (the project's D42/F114 "
                "grouping unit) on the 2,395 four-class peptides."}
    log(f"held-out 9-mer families: {len(sizes)} families over {len(common):,} peptides, "
        f"largest {int(sizes.max())}, Kish effective n {kish:.1f}")

    # ---- how much INDEPENDENT evidence is there per truth class? (step 4/5)
    cls_fam = {}
    for c in CLASSES:
        ps = [p for p in common if cell[p] == c]
        f = np.array([comp[p] for p in ps])
        sz = np.unique(f, return_counts=True)[1].astype(float)
        cls_fam[c] = {"n_peptides": len(ps), "n_9mer_families": int(len(sz)),
                      "kish_effective_n": float(sz.sum() ** 2 / (sz ** 2).sum()),
                      "largest_family": int(sz.max()) if len(sz) else 0}
    # families that straddle classes: a family containing both a BOTH and a NEITHER
    famcls = {}
    for p in common:
        famcls.setdefault(comp[p], set()).add(cell[p])
    REP["heldout_families"]["per_truth_class"] = cls_fam
    REP["heldout_families"]["families_containing_n_distinct_classes"] = {
        str(k): int(v) for k, v in
        pd.Series([len(v) for v in famcls.values()]).value_counts().sort_index().items()}
    REP["heldout_families"]["families_with_BOTH_and_NEITHER"] = int(
        sum(1 for v in famcls.values() if {"BOTH", "NEITHER"} <= v))
    log(f"  per-class families: " + " | ".join(
        f"{c} {cls_fam[c]['n_peptides']}p/{cls_fam[c]['n_9mer_families']}f "
        f"(Kish {cls_fam[c]['kish_effective_n']:.1f})" for c in CLASSES))

    # ------------------------------------------------------------- background
    BG = pd.read_csv(f"{REF}/bg_scores.csv.gz")
    BG["peptide"] = BG.peptide.astype(str)
    PRO = BG[BG.in_proteome_bg].reset_index(drop=True)
    TI = BG[BG.in_tier_bg].reset_index(drop=True)
    log(f"background: proteome {len(PRO):,} rows, tier {len(TI):,} rows")

    # length marginals
    def norm(d):
        s = float(sum(d.values()))
        return {int(k): v / s for k, v in d.items()}
    T1R = json.load(open(f"{REF}/t1_background_report.json"))
    LDs = T1R["length_distributions"]
    # DELIBERATE, DO NOT "CORRECT" TO A_groove. The published run took the
    # ligand_matched marginal from the A_strict ligand set and applied it to
    # every variant, A_groove included. The two sets differ (10,057 vs 10,918
    # ligands), so switching the key changes every quantile below and the
    # cutoffs stop matching the paper. The key is kept as it ran.
    lig = norm({int(k): v for k, v in LDs["A_strict:observed_positives"].items()})
    hld = norm({int(k): v for k, v in LDs["heldout_ba_all"].items()})
    uni = {L: 1.0 / (MAXLEN - MINLEN + 1) for L in range(MINLEN, MAXLEN + 1)}
    MARG = {"ligand_matched": lig, "uniform": uni, "heldout_matched": hld}
    REP["length_marginals"] = {k: {str(a): b for a, b in sorted(v.items())}
                               for k, v in MARG.items()}

    def weights(df, marg):
        cnt = df.len.value_counts().to_dict()
        w = df.len.map(lambda L: marg.get(int(L), 0.0) / cnt.get(int(L), 1)).values
        return w / w.sum() if w.sum() > 0 else w

    PRO_LEN = PRO.len.values.astype(np.int64)

    def weights_idx(ii, marg):
        """Per-row weights for a SUBSET (bootstrap resample) of PRO, using that
        subset's own per-length counts so the target length marginal is exact."""
        ln = PRO_LEN[ii]
        cnt = np.bincount(ln, minlength=MAXLEN + 1).astype(float)
        pv = np.array([marg.get(L, 0.0) for L in range(MAXLEN + 1)], float)
        per = np.where(cnt > 0, pv / np.maximum(cnt, 1), 0.0)
        w = per[ln]
        return w / w.sum() if w.sum() > 0 else w

    # ------------------------------------------------- 1. distributions and lengths
    REP["background_distributions"] = {}
    length_rows = []
    for tag in TAGS:
        d = {}
        for allo in ("DQ2.5", "DQ8"):
            col = f"ens_{tag}_{allo}"
            d[allo] = {"proteome": {}, "tier15": {}}
            for mname, marg in MARG.items():
                w = weights(PRO, marg)
                mu, sd = wmean_sd(PRO[col].values, w)
                qq = wquant(PRO[col].values, w, QGRID)
                d[allo]["proteome"][mname] = {
                    "n": int(len(PRO)), "mean": mu, "sd": sd,
                    "quantiles": {f"q{q:g}": float(v) for q, v in zip(QGRID, qq)}}
            mu, sd = float(TI[col].mean()), float(TI[col].std())
            d[allo]["tier15"] = {"n": int(len(TI)), "mean": mu, "sd": sd,
                                 "quantiles": {f"q{q:g}": float(np.quantile(TI[col], q))
                                               for q in QGRID}}
            # per length
            for L in range(MINLEN, MAXLEN + 1):
                s = PRO[PRO.len == L][col].values
                if len(s) == 0:
                    continue
                r = {"model": tag, "arm": allo, "set": "proteome", "len": L,
                     "n": len(s), "mean": float(s.mean()), "sd": float(s.std())}
                for q in QGRID:
                    r[f"q{q:g}"] = float(np.quantile(s, q))
                length_rows.append(r)
            s = TI[col].values
            r = {"model": tag, "arm": allo, "set": "tier15", "len": 15, "n": len(s),
                 "mean": float(s.mean()), "sd": float(s.std())}
            for q in QGRID:
                r[f"q{q:g}"] = float(np.quantile(s, q))
            length_rows.append(r)
        REP["background_distributions"][tag] = d
    LR = pd.DataFrame(length_rows)
    LR.to_csv(f"{OUT}/background_by_length.csv", index=False)

    # how much does length move the arm?
    REP["length_effect"] = {}
    for tag in TAGS:
        e = {}
        for allo in ("DQ2.5", "DQ8"):
            col = f"ens_{tag}_{allo}"
            sub = LR[(LR.model == tag) & (LR.arm == allo) & (LR.set == "proteome")]
            x, y = sub.len.values.astype(float), sub["mean"].values
            sl = float(np.polyfit(x, y, 1)[0])
            q95 = sub["q0.95"].values
            e[allo] = {
                "mean_slope_logit_per_residue": sl,
                "mean_at_len13": float(y[0]), "mean_at_len25": float(y[-1]),
                "mean_range_logits": float(y.max() - y.min()),
                "q95_min": float(q95.min()), "q95_max": float(q95.max()),
                "q95_range_logits": float(q95.max() - q95.min()),
                "spearman_score_vs_length_all_windows":
                    float(spearmanr(PRO.len.values, PRO[col].values)[0]),
                "pooled_sd_logits": float(PRO[col].std())}
            e[allo]["q95_range_in_pooled_sd"] = (e[allo]["q95_range_logits"]
                                                 / e[allo]["pooled_sd_logits"])
        REP["length_effect"][tag] = e
        log(f"  length effect {tag}: " + " | ".join(
            f"{a} slope {e[a]['mean_slope_logit_per_residue']:+.4f}/res, q95 spans "
            f"{e[a]['q95_range_logits']:.3f} logits" for a in ("DQ2.5", "DQ8")))

    # ----------------------- 2. does the library transfer? (the premise, re-measured)
    REP["library_vs_background"] = {}
    for tag in TAGS:
        E = pd.read_csv(f"{REF}/heldout_ensemble_{tag}.csv.gz")
        E["peptide"] = E.peptide.astype(str)
        E = E.set_index("peptide")
        d = {}
        wlig = weights(PRO, lig)
        for allo in ("DQ2.5", "DQ8"):
            col = f"score_{allo}"
            nb = [p for p in truth[allo] if not truth[allo][p] and p in E.index]
            snb = E.loc[nb, col].values
            bgs = PRO[f"ens_{tag}_{allo}"].values
            y = np.r_[np.zeros(len(bgs)), np.ones(len(snb))]
            s = np.r_[bgs, snb]
            t_lib = float(np.quantile(snb, 0.95))
            t_bg = float(wquant(bgs, wlig, [0.95])[0])
            d[allo] = {
                "n_library_nonbinders": len(nb), "n_background": int(len(bgs)),
                "auc_library_nonbinder_vs_background": float(roc_auc_score(y, s)),
                "median_library": float(np.median(snb)),
                "median_background_ligand_matched":
                    float(wquant(bgs, wlig, [0.5])[0]),
                "median_offset_logits": float(np.median(snb) - wquant(bgs, wlig, [0.5])[0]),
                "t_at_nominal_5pct_on_library": t_lib,
                "t_at_q95_on_background_ligand_matched": t_bg,
                "threshold_gap_logits": t_lib - t_bg,
                "background_fpr_at_library_threshold":
                    float(np.average(bgs >= t_lib, weights=wlig))}
        REP["library_vs_background"][tag] = d
        log(f"  transfer {tag}: " + " | ".join(
            f"{a} AUC(lib vs bg) {d[a]['auc_library_nonbinder_vs_background']:.4f}, "
            f"offset {d[a]['median_offset_logits']:+.3f}, t gap "
            f"{d[a]['threshold_gap_logits']:+.3f}" for a in ("DQ2.5", "DQ8")))

    # ------------------------------------------------------ 3. THE SWEEP
    sweep_rows, boot_rows, both_rows = [], [], []
    rng = np.random.default_rng(BOOT_SEED)
    famarr = fam.loc[common].values
    ufam = np.unique(famarr)
    fam_index = {f: np.where(famarr == f)[0] for f in ufam}
    boot_sets = []
    for _ in range(NBOOT):
        pick = rng.choice(ufam, size=len(ufam), replace=True)
        boot_sets.append(np.concatenate([fam_index[f] for f in pick]))

    for tag in TAGS:
        E = pd.read_csv(f"{REF}/heldout_ensemble_{tag}.csv.gz")
        E["peptide"] = E.peptide.astype(str)
        E = E.set_index("peptide")
        idx = [p for p in common if p in E.index]
        assert idx == common, f"{tag}: not every four-class peptide is scored"
        s25 = E.loc[common, "score_DQ2.5"].values
        s8 = E.loc[common, "score_DQ8"].values
        lens = np.array([len(p) for p in common])
        tru = np.array([cell[p] for p in common], dtype=object)
        wlig = weights(PRO, lig)
        bg25, bg8 = PRO[f"ens_{tag}_DQ2.5"].values, PRO[f"ens_{tag}_DQ8"].values
        # per-arm standardisation ON THE BACKGROUND (the brief's step 3)
        mu25, sd25 = wmean_sd(bg25, wlig)
        mu8, sd8 = wmean_sd(bg8, wlig)
        REP.setdefault("background_standardisation", {})[tag] = {
            "DQ2.5": {"mu": mu25, "sd": sd25}, "DQ8": {"mu": mu8, "sd": sd8},
            "marginal": "ligand_matched",
            "note": "z = (score - mu)/sd with mu,sd from the ligand-length-matched "
                    "proteome background. Thresholds are reported in BOTH raw logits "
                    "and these background z units so the two arms are comparable."}
        T25 = {q: float(wquant(bg25, wlig, [q])[0]) for q in QGRID}
        T8 = {q: float(wquant(bg8, wlig, [q])[0]) for q in QGRID}
        # per-length thresholds, same quantile levels
        T25L = {q: {L: float(np.quantile(PRO[PRO.len == L][f"ens_{tag}_DQ2.5"], q))
                    for L in range(MINLEN, MAXLEN + 1)} for q in QGRID}
        T8L = {q: {L: float(np.quantile(PRO[PRO.len == L][f"ens_{tag}_DQ8"], q))
                   for L in range(MINLEN, MAXLEN + 1)} for q in QGRID}

        for q25, q8 in itertools.product(QGRID, QGRID):
            for mode in ("single", "per_length"):
                if mode == "single":
                    t25v, t8v = T25[q25], T8[q8]
                    t25a = np.full(len(common), t25v)
                    t8a = np.full(len(common), t8v)
                else:
                    t25a = np.array([T25L[q25][min(max(L, MINLEN), MAXLEN)] for L in lens])
                    t8a = np.array([T8L[q8][min(max(L, MINLEN), MAXLEN)] for L in lens])
                    t25v, t8v = float("nan"), float("nan")
                called = four_class(s25 - t25a, s8 - t8a, 0.0, 0.0)
                m = metrics(tru, called)
                row = {"model": tag, "threshold_mode": mode, "q25": q25, "q8": q8,
                       "t25_logit": t25v, "t8_logit": t8v,
                       "t25_bg_z": (t25v - mu25) / sd25, "t8_bg_z": (t8v - mu8) / sd8,
                       "bg_tail_frac_DQ2.5": 1 - q25, "bg_tail_frac_DQ8": 1 - q8}
                row.update(m)
                sweep_rows.append(row)

        # ---- bootstrap the metrics over 9-mer families at FIXED thresholds
        for q25, q8 in itertools.product(QGRID, QGRID):
            t25v, t8v = T25[q25], T8[q8]
            called = four_class(s25, s8, t25v, t8v)
            acc, bal, mf = [], [], []
            rb, rn, r25, r8 = [], [], [], []
            for bi in boot_sets:
                mm = metrics(tru[bi], called[bi])
                acc.append(mm["accuracy"]); bal.append(mm["balanced_accuracy"])
                mf.append(mm["macro_f1"]); rb.append(mm["recall_BOTH"])
                rn.append(mm["recall_NEITHER"]); r25.append(mm["recall_DQ2.5-leaning"])
                r8.append(mm["recall_DQ8-leaning"])
            def q(a):
                a = np.asarray(a, float)
                return float(np.nanmean(a)), float(np.nanstd(a)), \
                    float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))
            pm = metrics(tru, called)
            for nm, a in (("accuracy", acc), ("balanced_accuracy", bal),
                          ("macro_f1", mf), ("recall_BOTH", rb),
                          ("recall_NEITHER", rn), ("recall_DQ2.5-leaning", r25),
                          ("recall_DQ8-leaning", r8)):
                mn, sd, lo, hi = q(a)
                boot_rows.append({"model": tag, "q25": q25, "q8": q8, "metric": nm,
                                  "boot_mean": mn, "boot_sd": sd, "ci_lo": lo,
                                  "ci_hi": hi, "point": pm[nm]})

        # ---------------------------------------------- 4. THE BOTH DIAGNOSIS
        bd = {"arm_correlation_overall_pearson": float(pearsonr(s25, s8)[0]),
              "arm_correlation_overall_spearman": float(spearmanr(s25, s8)[0]),
              "per_class": {}}
        for c in CLASSES:
            m = tru == c
            bd["per_class"][c] = {
                "n": int(m.sum()),
                "mean_s25": float(s25[m].mean()), "sd_s25": float(s25[m].std()),
                "mean_s8": float(s8[m].mean()), "sd_s8": float(s8[m].std()),
                "pearson_within_class": float(pearsonr(s25[m], s8[m])[0])}
        # (a) can either arm tell BOTH from the leaning class it must be told from?
        def auc_between(ca, cb, s, higher_is_ca=True):
            ma, mb = tru == ca, tru == cb
            y = np.r_[np.ones(ma.sum()), np.zeros(mb.sum())]
            v = np.r_[s[ma], s[mb]]
            a = float(roc_auc_score(y, v))
            return a if higher_is_ca else 1 - a
        bd["separability"] = {
            "BOTH_vs_DQ2.5leaning_by_DQ8_arm": auc_between("BOTH", "DQ2.5-leaning", s8),
            "BOTH_vs_DQ8leaning_by_DQ2.5_arm": auc_between("BOTH", "DQ8-leaning", s25),
            "BOTH_vs_NEITHER_by_mean": None, "BOTH_vs_NEITHER_by_min": None,
            "note": "A two-threshold rule can only put a peptide in BOTH by firing the "
                    "arm that a leaning peptide does not fire. These two AUCs are "
                    "therefore the ceiling on the BOTH cell, and 0.5 means no ceiling "
                    "above chance exists."}
        mb_, mn_ = tru == "BOTH", tru == "NEITHER"
        yb = np.r_[np.ones(mb_.sum()), np.zeros(mn_.sum())]
        bd["separability"]["BOTH_vs_NEITHER_by_mean"] = float(roc_auc_score(
            yb, np.r_[(s25[mb_] + s8[mb_]) / 2, (s25[mn_] + s8[mn_]) / 2]))
        bd["separability"]["BOTH_vs_NEITHER_by_min"] = float(roc_auc_score(
            yb, np.r_[np.minimum(s25[mb_], s8[mb_]), np.minimum(s25[mn_], s8[mn_])]))
        # (b) the conjunction arithmetic at every operating point
        for q25, q8 in itertools.product(QGRID, QGRID):
            t25v, t8v = T25[q25], T8[q8]
            m = tru == "BOTH"
            p25 = float((s25[m] >= t25v).mean())
            p8 = float((s8[m] >= t8v).mean())
            pb = float(((s25[m] >= t25v) & (s8[m] >= t8v)).mean())
            both_rows.append({"model": tag, "q25": q25, "q8": q8,
                              "t25_logit": t25v, "t8_logit": t8v,
                              "P_arm25_fires_on_true_BOTH": p25,
                              "P_arm8_fires_on_true_BOTH": p8,
                              "P_both_fire": pb, "product_if_independent": p25 * p8,
                              "ratio_observed_over_product":
                                  (pb / (p25 * p8)) if p25 * p8 > 0 else None,
                              "n_true_BOTH_called_BOTH": int(round(pb * m.sum())),
                              "n_true_BOTH": int(m.sum())})
        # (c) the best BOTH recall ANY threshold pair can reach, and its precision
        fine = np.round(np.arange(0.50, 0.9991, 0.01), 4)
        f25 = wquant(bg25, wlig, fine)
        f8 = wquant(bg8, wlig, fine)
        best, best_both = None, None
        for i, q25 in enumerate(fine):
            for j, q8 in enumerate(fine):
                t25v, t8v = float(f25[i]), float(f8[j])
                called = four_class(s25, s8, t25v, t8v)
                mm = metrics(tru, called)
                cand = {"q25": float(q25), "q8": float(q8), "t25_logit": t25v,
                        "t8_logit": t8v, **mm}
                if best is None or mm["balanced_accuracy"] > best["balanced_accuracy"]:
                    best = cand
                if best_both is None or mm["f1_BOTH"] > best_both["f1_BOTH"]:
                    best_both = cand
        bd["best_balanced_accuracy_on_fine_grid"] = best
        bd["best_f1_BOTH_on_fine_grid"] = best_both
        # (d) the alternative rule a BOTH call would actually need
        alt = {}
        mn_s = np.minimum(s25, s8)
        for q in (0.90, 0.95, 0.975, 0.99):
            tb = float(wquant(np.minimum(bg25, bg8), wlig, [q])[0])
            pred = mn_s >= tb
            t = tru == "BOTH"
            alt[f"min_rule_q{q:g}"] = {
                "t_min_logit": tb, "n_called": int(pred.sum()),
                "recall_BOTH": float((pred & t).sum() / t.sum()),
                "precision_BOTH": float((pred & t).sum() / pred.sum()) if pred.sum() else 0.0}
        bd["alternative_min_rule"] = alt
        REP.setdefault("both_diagnosis", {})[tag] = bd
        log(f"  BOTH {tag}: sep(BOTH vs DQ2.5lean | DQ8 arm) "
            f"{bd['separability']['BOTH_vs_DQ2.5leaning_by_DQ8_arm']:.4f} | "
            f"sep(BOTH vs DQ8lean | DQ2.5 arm) "
            f"{bd['separability']['BOTH_vs_DQ8leaning_by_DQ2.5_arm']:.4f} | best bal.acc "
            f"{best['balanced_accuracy']:.4f} (BOTH recall {best['recall_BOTH']:.4f})")

    SW = pd.DataFrame(sweep_rows)
    SW.to_csv(f"{OUT}/operating_point_sweep.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(f"{OUT}/operating_point_bootstrap.csv", index=False)
    pd.DataFrame(both_rows).to_csv(f"{OUT}/both_cell_conjunction.csv", index=False)

    # -------------------------------------- 5. THRESHOLD stability, both methods
    REP["threshold_stability"] = {}
    PP = pd.read_csv(f"{REF}/bg_proteome.csv.gz")
    PP["peptide"] = PP.peptide.astype(str)
    acc_of = dict(zip(PP.peptide, PP.acc.astype(str)))
    pa = np.array([acc_of[p] for p in PRO.peptide])
    UA, _inv = np.unique(pa, return_inverse=True)
    AI = {i: np.where(_inv == i)[0] for i in range(len(UA))}
    log(f"background bootstrap unit: {len(UA):,} source proteins over {len(PRO):,} windows")
    for tag in TAGS:
        E = pd.read_csv(f"{REF}/heldout_ensemble_{tag}.csv.gz")
        E["peptide"] = E.peptide.astype(str)
        E = E.set_index("peptide")
        d = {}
        wlig = weights(PRO, lig)
        for allo in ("DQ2.5", "DQ8"):
            nb = [p for p in truth[allo] if not truth[allo][p] and p in E.index]
            cnb = components(sorted(nb))
            fa = np.array([cnb[p] for p in nb])
            uf = np.unique(fa)
            fi = {f: np.where(fa == f)[0] for f in uf}
            sz = np.array([len(fi[f]) for f in uf], float)
            snb = E.loc[nb, f"score_{allo}"].values
            r2 = np.random.default_rng(BOOT_SEED + 1)
            lib_t = []
            for _ in range(NBOOT):
                pk = r2.choice(uf, size=len(uf), replace=True)
                ii = np.concatenate([fi[f] for f in pk])
                lib_t.append(float(np.quantile(snb[ii], 0.95)))
            # background quantile, resampled over SOURCE PROTEINS
            bgs = PRO[f"ens_{tag}_{allo}"].values
            r3 = np.random.default_rng(BOOT_SEED + 2)
            bg_t = []
            for _ in range(min(NBOOT, 200)):
                pk = r3.integers(0, len(UA), len(UA))
                ii = np.concatenate([AI[int(x)] for x in pk])
                bg_t.append(float(wquant(bgs[ii], weights_idx(ii, lig), [0.95])[0]))
            d[allo] = {
                "library_method": {
                    "n_nonbinders": len(nb), "n_9mer_families": int(len(uf)),
                    "kish_effective_n": float(sz.sum() ** 2 / (sz ** 2).sum()),
                    "point_t_q95": float(np.quantile(snb, 0.95)),
                    "boot_sd_logits": float(np.std(lib_t)),
                    "ci95": [float(np.percentile(lib_t, 2.5)),
                             float(np.percentile(lib_t, 97.5))],
                    "ci_width_logits": float(np.percentile(lib_t, 97.5)
                                             - np.percentile(lib_t, 2.5)),
                    "resampling_unit": "9-mer connected component of the non-binders"},
                "background_method": {
                    "n_windows": int(len(bgs)), "n_source_proteins": int(len(UA)),
                    "point_t_q95": float(wquant(bgs, wlig, [0.95])[0]),
                    "boot_sd_logits": float(np.std(bg_t)),
                    "ci95": [float(np.percentile(bg_t, 2.5)),
                             float(np.percentile(bg_t, 97.5))],
                    "ci_width_logits": float(np.percentile(bg_t, 97.5)
                                             - np.percentile(bg_t, 2.5)),
                    "resampling_unit": "source protein accession",
                    "nboot": len(bg_t)}}
            log(f"  stability {tag}/{allo}: library t {d[allo]['library_method']['point_t_q95']:+.4f} "
                f"sd {d[allo]['library_method']['boot_sd_logits']:.4f} (CI width "
                f"{d[allo]['library_method']['ci_width_logits']:.4f}) | background t "
                f"{d[allo]['background_method']['point_t_q95']:+.4f} sd "
                f"{d[allo]['background_method']['boot_sd_logits']:.4f} (CI width "
                f"{d[allo]['background_method']['ci_width_logits']:.4f})")
        REP["threshold_stability"][tag] = d

    # -------------------------------------- 6. is there a usable operating point?
    ver = {}
    for tag in TAGS:
        S = SW[(SW.model == tag) & (SW.threshold_mode == "single")]
        bb = S.loc[S.balanced_accuracy.idxmax()]
        ba = S.loc[S.accuracy.idxmax()]
        bf = S.loc[S.macro_f1.idxmax()]
        ver[tag] = {
            "best_balanced_accuracy": {k: (float(bb[k]) if isinstance(bb[k], (int, float, np.floating)) else bb[k])
                                       for k in ("q25", "q8", "t25_logit", "t8_logit",
                                                 "accuracy", "balanced_accuracy", "macro_f1",
                                                 "recall_BOTH", "recall_NEITHER",
                                                 "recall_DQ2.5-leaning", "recall_DQ8-leaning")},
            "best_accuracy": {k: float(ba[k]) for k in ("q25", "q8", "accuracy",
                                                        "balanced_accuracy", "macro_f1")},
            "best_macro_f1": {k: float(bf[k]) for k in ("q25", "q8", "accuracy",
                                                        "balanced_accuracy", "macro_f1")},
            "n_sweep_points_beating_always_NEITHER_on_accuracy":
                int((S.accuracy > REP["always_neither_accuracy"]).sum()),
            "n_sweep_points": int(len(S))}
    REP["verdict_inputs"] = ver
    REP["reference_classifiers"] = {
        "always_NEITHER": metrics(np.array([cell[p] for p in common], dtype=object),
                                  np.array(["NEITHER"] * len(common), dtype=object)),
        "note": "balanced accuracy of always-NEITHER is 0.25 by construction; its "
                "accuracy is the bar accuracy must clear and does not."}

    REP["artefacts"] = {f: md5file(f"{OUT}/{f}") for f in
                        ("operating_point_sweep.csv", "operating_point_bootstrap.csv",
                         "both_cell_conjunction.csv", "background_by_length.csv")}
    with open(f"{OUT}/allotype_cutoffs_report.json", "w") as fh:
        json.dump(REP, fh, indent=1, sort_keys=True, default=str)
    # verification: re-read and check the keys a reader will quote
    back = json.load(open(f"{OUT}/allotype_cutoffs_report.json"))
    need = ["truth_counts", "always_neither_accuracy", "heldout_families",
            "background_distributions", "length_effect", "library_vs_background",
            "both_diagnosis", "threshold_stability", "verdict_inputs",
            "both_truth_stability_ladder", "background_standardisation"]
    miss = [k for k in need if not back.get(k)]
    if miss:
        sys.exit(f"FATAL: report missing {miss}")
    log(f"report verified: {OUT}/allotype_cutoffs_report.json "
        f"({md5file(f'{OUT}/allotype_cutoffs_report.json')})")
    print("ALLOTYPE_CUTOFFS_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
