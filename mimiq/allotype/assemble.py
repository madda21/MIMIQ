#!/usr/bin/env python3
"""Build the allotype training sets.
This reproduces our published run and is not portable: it reads the
workspace the paper's runs were done in.
"""
import argparse
import collections
import gzip
import json
import os
import re
import sys

import numpy as np
import pandas as pd


from .common import (AA20, CORE, DATA, DQ25_ALLELE, DQ8_ALLELE, MAXLEN, MINLEN, ROOT,
                     T500, V8, VALID, components, is_canonical, log, md5file, md5str,
                     norm_acc, normalise, read_fasta, split_bucket, write_stage)

from ..paths import require_published_workspace

PSEUDO_FILE = f"{ROOT}/refdata/netmhciipan43/NetMHCIIpan_train/pseudosequence.2023.dat"
BA_GLOB = [f"{ROOT}/refdata/netmhciipan43/NetMHCIIpan_train/c00{i}_ba" for i in range(5)]
FASTA = f"{ROOT}/inputs_frozen/human_sp.fasta"
SYSPSM = f"{ROOT}/analysis/db_survey/systemhc/work/systemhc_dq_psms.tsv.gz"
IEDB_DIR = f"{ROOT}/analysis/db_survey/iedb/lists"

# Checksums of the frozen inputs. A changed input would shift every number
# downstream without raising an error, so a mismatch stops the run.
EXPECT_MD5 = {
    FASTA: "77120a6163f1f4f0047350fbd34f49ef",
    SYSPSM: "558f3bf5aaf6324fc7c75b85d9573069",
}
UNIPROT_IN_ANTIGEN = re.compile(r"UniProt:([A-Z0-9]+)")
ACC_IN_PROTEIN = re.compile(r"\b(?:sp|tr)\|([A-Z0-9]+)\|")


def main():
    require_published_workspace(
        "mimiq assemble-allotype", ROOT,
        "assembles the training sets for the allotype model reported in the paper")
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ligands", type=int, default=250,
                    help="D20: minimum distinct ligands for a groove to enter the assembly")
    ap.add_argument("--mask-scope", default="all_dq", choices=["all_dq", "own_groove"])
    ap.add_argument("--holdout-ba", default="all", choices=["all", "nonbinders"])
    ap.add_argument("--ratio-other", type=float, default=1.5)
    ap.add_argument("--ratio-generated", type=float, default=1.5)
    ap.add_argument("--flank", type=int, default=2, help="Figure-1 extension per terminus")
    ap.add_argument("--pos-len-filter", default="match_draw_range",
                    choices=["match_draw_range", "keep_all"],
                    help="match_draw_range (DEFAULT) restricts the TRAINING FRAME to "
                         "peptides of MINLEN..MAXLEN (13-25), the same range the generated "
                         "unlabelled windows are drawn from. 17.4%% of positives are "
                         "10-12 aa and NO generated window can be, so keeping them leaves "
                         "length as a free one-way discriminator (length alone AUC 0.58, "
                         "KS D=0.175). The held-out BA set is entirely 13-21 aa, so this "
                         "costs nothing at evaluation. Short and over-long ligands are "
                         "STILL masked and STILL rejected from draws -- only the training "
                         "rows go. keep_all reproduces the leaky behaviour for comparison.")
    ap.add_argument("--seed", type=int, default=20261008)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    REP = {"args": vars(a)}

    # 0. input integrity
    for p, want in EXPECT_MD5.items():
        got = md5file(p)
        if got != want:
            sys.exit(f"FATAL: {p} md5 {got} != expected {want}. Inputs are frozen; "
                     f"a change here invalidates every number downstream.")
        log(f"input handshake OK  {os.path.basename(p)}  {got}")
    REP["input_md5"] = {os.path.relpath(p, ROOT): md5file(p) for p in
                        [FASTA, SYSPSM, PSEUDO_FILE] + BA_GLOB}

    # 1. grooves
    PS = pd.read_csv(PSEUDO_FILE, sep=r"\s+", header=None, names=["allele", "pseudo"])
    pmap = dict(zip(PS.allele, PS.pseudo))
    if DQ25_ALLELE not in pmap or DQ8_ALLELE not in pmap:
        sys.exit("FATAL: canonical DQ2.5/DQ8 allele keys absent from pseudosequence file")
    P25, P8 = pmap[DQ25_ALLELE], pmap[DQ8_ALLELE]
    log(f"DQ2.5 pseudo {P25}")
    log(f"DQ8   pseudo {P8}")
    assert len(P25) == len(P8) == 34
    by_pseudo = collections.defaultdict(list)
    for al, ps in pmap.items():
        by_pseudo[ps].append(al)
    REP["pseudo"] = {"dq25": P25, "dq8": P8,
                     "n_alleles_sharing_dq25": len(by_pseudo[P25]),
                     "n_alleles_sharing_dq8": len(by_pseudo[P8])}
    log(f"alleles sharing the DQ2.5 groove: {len(by_pseudo[P25])}; DQ8: {len(by_pseudo[P8])}")

    # 2. proteome
    SEQ = {}
    for acc, s in read_fasta(FASTA):
        SEQ[norm_acc(acc)] = s.upper()
    log(f"frozen proteome: {len(SEQ):,} sequences, {sum(map(len, SEQ.values())):,} residues")
    REP["proteome"] = {"file": os.path.relpath(FASTA, ROOT), "n_seq": len(SEQ),
                       "n_residues": int(sum(map(len, SEQ.values()))),
                       "release": "UniProt 2026_02 reviewed human SwissProt, frozen at "
                                  "run time and not re-downloadable"}
    # 9-mer -> accessions, for locating a peptide whose declared accession is absent or
    # wrong. Exact: the candidate is confirmed with str.find, never by the k-mer alone.
    KMER = collections.defaultdict(list)
    for acc, s in SEQ.items():
        for i in range(len(s) - CORE + 1):
            KMER[s[i:i + CORE]].append(acc)
    log(f"proteome 9-mer index: {len(KMER):,} distinct 9-mers")

    def _find_all(s, pep):
        """Every start offset of pep in s, including overlapping repeats."""
        out, i = [], s.find(pep)
        while i >= 0:
            out.append(i)
            i = s.find(pep, i + 1)
        return out

    def locate_all(pep, declared):
        """EVERY occurrence of pep in EVERY protein: [(acc, start1, end1), ...], declared
        accessions first so element 0 keeps the primary-accession semantics the split
        grouping uses.

        Every site matters: masking only the first leaves the other copies
        drawable into the unlabelled pool. 4,683 positives occur in more than one
        protein, which left 31,247 residues (9.8%) unmasked across 372
        ligand-bearing proteins that were never masked at all. The exact-string
        reject catches a window identical to a ligand but not one that merely
        overlaps it by a core's length or more; that overlapping window shares a
        register with the ligand, and it is the channel this closes.
        """
        hits, seen_acc = [], set()
        cands = list(declared)
        if len(pep) >= CORE:
            cands += [acc for acc in KMER.get(pep[:CORE], ()) if acc not in set(declared)]
        for acc in cands:
            if acc in seen_acc:
                continue
            seen_acc.add(acc)
            s = SEQ.get(acc)
            if not s:
                continue
            for i in _find_all(s, pep):
                hits.append((acc, i + 1, i + len(pep)))
        return hits

    # 3. held-out BA set
    ba = []
    for p in BA_GLOB:
        ba.append(pd.read_csv(p, sep=r"\s+", header=None,
                              names=["peptide", "target", "allele", "ctx"]))
    BA = pd.concat(ba, ignore_index=True)
    BA["peptide_norm"] = BA.peptide.map(normalise)
    nc = int((~BA.peptide_norm.map(is_canonical)).sum())
    BA = BA[BA.peptide_norm.map(is_canonical)].copy()
    log(f"NetMHCIIpan BA rows {len(BA) + nc:,} | non-canonical dropped {nc:,}")

    ba_rows, ba_report = [], {}
    for name, strict_allele, pseudo in (("DQ2.5", DQ25_ALLELE, P25), ("DQ8", DQ8_ALLELE, P8)):
        for defn, sel in (("strict", BA.allele == strict_allele),
                          ("groove", BA.allele.isin(by_pseudo[pseudo]))):
            S = BA[sel].copy()
            S["is_nonbinder"] = S.target.astype(float) < T500
            d = S.drop_duplicates("peptide_norm")
            ba_report[f"{name}_{defn}"] = {
                "rows": int(len(S)),
                "distinct_peptides": int(d.peptide_norm.nunique()),
                "nonbinders_distinct": int(d[d.is_nonbinder].peptide_norm.nunique()),
                "binders_distinct": int(d[~d.is_nonbinder].peptide_norm.nunique()),
                "alleles": sorted(S.allele.unique().tolist()),
            }
            if defn == "groove":
                for r in d.itertuples():
                    ba_rows.append((name, r.peptide_norm, float(r.target),
                                    bool(r.is_nonbinder), r.allele))
    for k, v in ba_report.items():
        log(f"BA {k:<14} rows {v['rows']:>6,}  distinct {v['distinct_peptides']:>6,}  "
            f"NONBINDERS {v['nonbinders_distinct']:>6,}  binders {v['binders_distinct']:>6,}")
    REP["heldout_ba"] = ba_report
    HB = pd.DataFrame(ba_rows, columns=["allotype", "peptide", "target",
                                        "is_nonbinder", "ba_allele"])
    # The expected counts, checked rather than assumed.
    exp = {"DQ2.5": 1893, "DQ8": 2478}
    for k, n in exp.items():
        got = int(HB[(HB.allotype == k) & HB.is_nonbinder].peptide.nunique())
        log(f"measured NON-BINDERS {k}: {got:,}  (expected ~{n:,})  "
            f"{'MATCH' if got == n else 'MISMATCH'}")
        REP.setdefault("nonbinder_handshake", {})[k] = {"measured": got, "expected": n,
                                                        "match": got == n}

    if a.holdout_ba == "all":
        HOLD = set(HB.peptide)
    else:
        HOLD = set(HB[HB.is_nonbinder].peptide)
    log(f"hold-out set (--holdout-ba {a.holdout_ba}): {len(HOLD):,} distinct peptides; "
        f"the alternative would be "
        f"{len(set(HB[HB.is_nonbinder].peptide)) if a.holdout_ba == 'all' else len(set(HB.peptide)):,}")
    REP["holdout_size"] = {"used": len(HOLD),
                           "all_measured": int(HB.peptide.nunique()),
                           "nonbinders_only": int(HB[HB.is_nonbinder].peptide.nunique())}

    # 4. SysteMHC positives
    SY = pd.read_csv(SYSPSM, sep="\t", low_memory=False)
    log(f"SysteMHC PSM table: {len(SY):,} rows, {SY.allele.nunique()} alleles")
    SY["pep"] = SY.peptide_norm.map(normalise)
    # The input is already normalised, so this must be a no-op. Checked rather than
    # assumed: a normaliser that disagreed would silently split peptide identities.
    changed = int((SY.pep != SY.peptide_norm.astype(str)).sum())
    log(f"SysteMHC: our normaliser changed {changed:,} of {len(SY):,} already-normalised "
        f"strings (expected 0)")
    REP["systemhc_renorm_changed"] = changed
    sy_nc = int((~SY.pep.map(is_canonical)).sum())
    SY = SY[SY.pep.map(is_canonical)].copy()
    SY = SY[SY.allele.isin(pmap)].copy()
    SY["pseudo"] = SY.allele.map(pmap)
    log(f"SysteMHC usable: {len(SY):,} rows | non-canonical dropped {sy_nc:,} | "
        f"{SY.pseudo.nunique()} distinct grooves")

    def sys_accs(protein_field):
        return [norm_acc(x) for x in ACC_IN_PROTEIN.findall(str(protein_field))]

    # 5. IEDB positives
    # POSITIVE EVIDENCE, stated: a peptide is an IEDB positive for an allotype if it has
    # at least one ELUTION row (n_elution > 0) or a binding-assay call of 'binder' at the
    # 500 nM cut. MEDi (reference 1040686 / PMID 35486722) is binarised re-deposited data
    # and is excluded from the BINDING evidence, which is why the survey emitted
    # *_binding_excl_medi: its DQ8 binding count falls 2,617 -> 1,359. Elution rows are
    # kept regardless, since MEDi is a binding re-deposition.
    iedb_rows = {"strict": [], "groove": []}
    iedb_report = {}
    for name, tag in (("DQ2.5", "dq25"), ("DQ8", "dq8")):
        for defn in ("strict", "groove"):
            f = f"{IEDB_DIR}/iedb_{tag}_{defn}_table.tsv"
            I = pd.read_csv(f, sep="\t", low_memory=False)
            I["pep"] = I.peptide.map(normalise)
            I = I[I.pep.map(is_canonical)].copy()
            elut = I.n_elution.fillna(0).astype(int) > 0
            bind = (I.call_500nM.astype(str) == "binder") & (~I.is_medi.astype(bool))
            keep = I[elut | bind].copy()
            iedb_report[f"{name}_{defn}"] = {
                "file": os.path.relpath(f, ROOT), "md5": md5file(f),
                "table_rows": int(len(I)),
                "elution_positive": int(elut.sum()),
                "binding_binder_exclMEDi": int(bind.sum()),
                "positives_union": int(len(keep)),
                "medi_flagged_in_table": int(I.is_medi.astype(bool).sum()),
            }
            for r in keep.itertuples():
                accs = [norm_acc(x) for x in
                        UNIPROT_IN_ANTIGEN.findall(str(r.source_antigens))]
                iedb_rows[defn].append((name, r.pep, accs,
                                        "elution" if r.n_elution > 0 else "binding"))
    for k, v in iedb_report.items():
        log(f"IEDB {k:<14} elution {v['elution_positive']:>6,}  "
            f"binding(binder, excl MEDi) {v['binding_binder_exclMEDi']:>5,}  "
            f"union {v['positives_union']:>6,}")
    REP["iedb"] = iedb_report

    # 6. positive frames
    # One row per (groove, peptide). `defn` selects which alleles count as DQ2.5 / DQ8.
    def build_positives(defn):
        """-> DataFrame[pseudo, peptide, source_db, declared_accs], one row per
        (groove pseudosequence, peptide).

        STRICT: a SysteMHC row counts for the DQ2.5 or DQ8 groove only if its own allele
        string is the canonical one; rows from the other pseudosequence-identical alleles
        are discarded for those two grooves (they remain available through their own
        groove, which is a different pseudosequence only if it differs).
        GROOVE: every pseudosequence-identical allele contributes.
        The IEDB side uses that definition's own verified table.
        """
        rows = []
        for r in SY.itertuples():
            if defn == "strict" and r.pseudo in (P25, P8) \
                    and r.allele not in (DQ25_ALLELE, DQ8_ALLELE):
                continue
            rows.append((r.pseudo, r.pep, "spectral", sys_accs(r.protein)))
        for name, pep, accs, ev in iedb_rows[defn]:
            rows.append((P25 if name == "DQ2.5" else P8, pep, "iedb", accs))
        D = pd.DataFrame(rows, columns=["pseudo", "peptide", "source_db", "declared_accs"])
        agg = (D.groupby(["pseudo", "peptide"])
                .agg(source_db=("source_db", lambda v: "both" if len(set(v)) > 1 else v.iloc[0]),
                     declared_accs=("declared_accs", lambda v: sorted({x for l in v for x in l})))
                .reset_index())
        return agg

    POS = {d: build_positives(d) for d in ("strict", "groove")}
    for d, P in POS.items():
        n25 = int((P.pseudo == P25).sum())
        n8 = int((P.pseudo == P8).sum())
        log(f"positives [{d}]: {len(P):,} (groove,peptide) over {P.pseudo.nunique()} "
            f"grooves | DQ2.5 {n25:,} | DQ8 {n8:,}")
        REP.setdefault("positives_raw", {})[d] = {
            "groove_peptide_rows": int(len(P)), "grooves": int(P.pseudo.nunique()),
            "dq25": n25, "dq8": n8,
            "distinct_peptides": int(P.peptide.nunique())}

    # 7. locate every positive peptide
    allpep = sorted(set(POS["groove"].peptide) | set(POS["strict"].peptide))
    declared = collections.defaultdict(set)
    for P in POS.values():
        for r in P.itertuples():
            declared[r.peptide].update(r.declared_accs)
    loc, locs, how = {}, {}, collections.Counter()
    n_multi_prot = n_multi_occ = n_extra_sites = 0
    for p in allpep:
        hits = locate_all(p, sorted(declared.get(p, ())))
        if not hits:
            how["unlocated"] += 1
            continue
        locs[p] = hits                     # ALL sites -> masking
        loc[p] = hits[0]                   # primary site -> the acc column / split
        how["located"] += 1
        n_extra_sites += len(hits) - 1
        if len(hits) > 1:
            n_multi_occ += 1
        if len({acc for acc, _, _ in hits}) > 1:
            n_multi_prot += 1
    n_loc = len(loc)
    log(f"  occurrences: {n_multi_occ:,} positives occur more than once ({n_extra_sites:,} "
        f"extra sites beyond the first); {n_multi_prot:,} occur in more than one protein. "
        f"ALL sites are masked.")
    log(f"source-protein location, all positives: {n_loc:,}/{len(allpep):,} "
        f"= {100 * n_loc / max(1, len(allpep)):.2f}% located in the frozen human proteome")
    log(f"  by route: {dict(how)}")
    REP["location"] = {"positives_distinct": len(allpep), "located": n_loc,
                       "fraction_located": n_loc / max(1, len(allpep)),
                       "by_route": dict(how),
                       "positives_with_multiple_occurrences": n_multi_occ,
                       "positives_in_multiple_proteins": n_multi_prot,
                       "extra_sites_masked_beyond_first": n_extra_sites,
                       "note": "The human proteome is reviewed human SwissProt only, so a "
                               "positive whose source antigen is non-human (e.g. "
                               "Mycobacterium tuberculosis PPE68) cannot be located "
                               "and contributes no protein to the masking."}
    # per-allotype location fraction
    for d in ("strict", "groove"):
        for nm, ps in (("dq25", P25), ("dq8", P8)):
            s = set(POS[d][POS[d].pseudo == ps].peptide)
            REP["location"].setdefault("per_allotype", {})[f"{d}_{nm}"] = {
                "n": len(s), "located": len(s & set(loc)),
                "fraction": (len(s & set(loc)) / len(s)) if s else None}
            log(f"  located [{d} {nm}]: {len(s & set(loc)):,}/{len(s):,} = "
                f"{100 * len(s & set(loc)) / max(1, len(s)):.2f}%")

    # 8. Figure-1 masking: the global mask
    # Known binding regions are masked and extended by --flank residues each side.
    # --mask-scope all_dq takes the union over every groove in the assembly, which also
    # makes the generated pool identical across assemblies, so they compare.
    def mask_intervals(scope_pseudos):
        """accession -> sorted list of 0-based half-open masked [lo, hi)."""
        iv = collections.defaultdict(list)
        for r in POS["groove"].itertuples():
            if scope_pseudos is not None and r.pseudo not in scope_pseudos:
                continue
            for acc, s1, e1 in locs.get(r.peptide, ()):
                lo = max(0, (s1 - 1) - a.flank)
                hi = min(len(SEQ[acc]), e1 + a.flank)
                iv[acc].append((lo, hi))
        out = {}
        for acc, L in iv.items():
            L.sort()
            m = [list(L[0])]
            for lo, hi in L[1:]:
                if lo <= m[-1][1]:
                    m[-1][1] = max(m[-1][1], hi)
                else:
                    m.append([lo, hi])
            out[acc] = [tuple(x) for x in m]
        return out

    MASK_ALL = mask_intervals(None)
    log(f"masked proteins [all_dq]: {len(MASK_ALL):,} | masked intervals "
        f"{sum(len(v) for v in MASK_ALL.values()):,} | masked residues "
        f"{sum(hi - lo for v in MASK_ALL.values() for lo, hi in v):,}")

    def retained_segments(mask):
        """accession -> list of (lo, hi) retained segments of length >= MINLEN.

        The complement of the masked intervals, with every segment shorter than the
        minimum peptide length discarded."""
        seg = {}
        n_all = n_kept = 0
        for acc, iv in mask.items():
            s = SEQ[acc]
            keep, prev = [], 0
            for lo, hi in iv:
                if lo > prev:
                    keep.append((prev, lo))
                prev = max(prev, hi)
            if prev < len(s):
                keep.append((prev, len(s)))
            n_all += len(keep)
            kept = [(lo, hi) for lo, hi in keep if hi - lo >= MINLEN]
            n_kept += len(kept)
            if kept:
                seg[acc] = kept
        return seg, n_all, n_kept

    SEGS_ALL, n_seg_all, n_seg_kept = retained_segments(MASK_ALL)
    log(f"retained segments [all_dq]: {n_seg_all:,} total, {n_seg_kept:,} with length "
        f">= {MINLEN} kept ({n_seg_all - n_seg_kept:,} discarded as too short); "
        f"{len(SEGS_ALL):,} proteins usable")
    REP["masking"] = {
        "scope": a.mask_scope, "flank_per_terminus": a.flank,
        "proteins_masked": len(MASK_ALL),
        "masked_intervals": sum(len(v) for v in MASK_ALL.values()),
        "masked_residues": int(sum(hi - lo for v in MASK_ALL.values() for lo, hi in v)),
        "retained_segments_total": n_seg_all,
        "retained_segments_kept_ge_minlen": n_seg_kept,
        "retained_segments_discarded_short": n_seg_all - n_seg_kept,
        "proteins_with_usable_segment": len(SEGS_ALL),
        "min_peptide_length": MINLEN,
    }
    # 9. the generated unlabelled
    POSSET_ALL = set(POS["groove"].peptide) | set(POS["strict"].peptide)

    def window_tables(segs):
        """For every peptide length L in [MINLEN, MAXLEN], a flat table of the retained
        segments that can hold a window of that length, with the cumulative count of
        valid start positions. A draw is then one uniform float plus a searchsorted, so
        the cost does not grow with the number of proteins."""
        flat_acc = np.array([acc for acc in sorted(segs) for _ in segs[acc]], dtype=object)
        flat_lo = np.array([lo for acc in sorted(segs) for lo, hi in segs[acc]], dtype=np.int64)
        flat_hi = np.array([hi for acc in sorted(segs) for lo, hi in segs[acc]], dtype=np.int64)
        tabs = {}
        for L in range(MINLEN, MAXLEN + 1):
            n = flat_hi - flat_lo - L + 1          # valid starts per segment
            keep = n > 0
            if not keep.any():
                tabs[L] = None
                continue
            w = n[keep].astype(np.int64)
            tabs[L] = (flat_acc[keep], flat_lo[keep], np.cumsum(w), int(w.sum()))
        return tabs

    def generate(want, length_pool, mask, tabs, seen):
        """Draw L from the POSITIVES' length distribution, then a window of length L
        uniformly over every valid start position lying inside a SINGLE retained
        segment. Never spanning a masked interval is structural, because a window
        inside one retained segment cannot reach a masked position; it is additionally
        ASSERTED on every accepted draw, and the assertion failing kills the stage
        rather than silently emitting a junction sequence."""
        out, tries, rejected = [], 0, 0
        cap = max(want * 200, 20000)
        while len(out) < want and tries < cap:
            tries += 1
            L = int(length_pool[rng.integers(len(length_pool))])
            t = tabs.get(L)
            if t is None:
                rejected += 1
                continue
            accs, los, cum, tot = t
            # ONE uniform integer over every valid start position in every retained
            # segment: searchsorted picks the segment, the remainder picks the offset.
            # That is exactly uniform over windows, not over segments.
            u = int(rng.integers(0, tot))
            k = int(np.searchsorted(cum, u, side="right"))
            base = int(cum[k - 1]) if k else 0
            st = int(los[k]) + (u - base)
            acc = accs[k]
            cand = SEQ[acc][st:st + L]
            if len(cand) != L or not is_canonical(cand) or cand in POSSET_ALL \
                    or cand in seen or cand in HOLD:
                rejected += 1
                continue
            for mlo, mhi in mask.get(acc, ()):
                if st < mhi and (st + L) > mlo:
                    sys.exit(f"FATAL: generated window {acc}:{st}-{st + L} spans masked "
                             f"interval [{mlo},{mhi}) -- the retained-segment draw is wrong")
            seen.add(cand)
            out.append((cand, acc, st + 1, st + L))
        return out, tries, rejected

    TABS_ALL = window_tables(SEGS_ALL)
    _navail = {L: (int(TABS_ALL[L][3]) if TABS_ALL[L] else 0) for L in range(MINLEN, MAXLEN + 1)}
    log(f"valid windows available per length (all_dq mask): {_navail}")
    REP["masking"]["valid_windows_per_length"] = _navail

    # 10. assemble datasets
    def assemble(model, defn):
        P = POS[defn]
        if model == "A":
            keep_ps = {P25, P8}
        else:
            byg = P.groupby("pseudo").peptide.nunique()
            keep_ps = set(byg[byg >= a.min_ligands].index) | {P25, P8}
        P = P[P.pseudo.isin(keep_ps)].copy()
        # LENGTH FLOOR, applied to the training frame only: the masking and the
        # positive set are untouched, so every short or over-long ligand is still
        # masked and still rejected from the generated draws. It also makes the
        # training stage's own drop of unembeddable rows a no-op, so the counts
        # reported here are the counts trained on.
        n_pre_len = len(P)
        if a.pos_len_filter == "match_draw_range":
            pl = P.peptide.str.len()
            P = P[(pl >= MINLEN) & (pl <= MAXLEN)].copy()
        n_len_dropped = n_pre_len - len(P)
        # positives in the hold-out set are removed from the TRAINING FRAME entirely
        n_before = len(P)
        in_hold = P.peptide.isin(HOLD)
        n_pos_lost = int(in_hold.sum())
        P = P[~in_hold].copy()
        groups = {ps: f"G{i:02d}" for i, ps in enumerate(sorted(P.pseudo.unique()))}
        P["pseudo_group"] = P.pseudo.map(groups)
        log(f"[{model}/{defn}] grooves {len(groups)} | positives {len(P):,} "
            f"(dropped {n_pos_lost:,} in the held-out BA set; dropped {n_len_dropped:,} "
            f"outside {MINLEN}-{MAXLEN} aa by --pos-len-filter {a.pos_len_filter})")

        prim = {}
        for r in P.itertuples():
            if r.peptide not in prim:
                h = loc.get(r.peptide)
                prim[r.peptide] = h[0] if h else ""
        out = []
        pos_of = {pg: set(g.peptide) for pg, g in P.groupby("pseudo_group")}
        sdb = dict(zip(P.peptide, P.source_db))
        gen_stats = {}
        seen_gen = set()
        for pg in sorted(pos_of):
            ps = [k for k, v in groups.items() if v == pg][0]
            own = pos_of[pg]
            for p in sorted(own):
                out.append((pg, ps, p, prim.get(p, ""), 1, "observed", sdb.get(p, "")))
            # --- other-groove ligands as UNLABELLED (nnPU pi_oth), never negatives
            if a.ratio_other > 0:
                elig = sorted(set(P.peptide) - own)
                want = int(a.ratio_other * len(own))
                if elig and want > 0:
                    pick = rng.choice(len(elig), size=min(want, len(elig)), replace=False)
                    for i in pick:
                        q = elig[int(i)]
                        out.append((pg, ps, q, prim.get(q, ""), 0, "other_allotype",
                                    sdb.get(q, "")))
            # --- generated, by the Figure-1 procedure
            if a.mask_scope == "own_groove":
                mk = mask_intervals({ps})
                sg, _, _ = retained_segments(mk)
                tb = window_tables(sg)
            else:
                mk, tb = MASK_ALL, TABS_ALL
            # sorted(), not set iteration: generate() indexes this pool by position, so
            # an unordered pool makes the realised draws depend on hash randomisation.
            lens = np.array(sorted(len(p) for p in own if MINLEN <= len(p) <= MAXLEN))
            if len(lens) == 0:
                lens = np.array([15])
            g, tries, rej = generate(int(a.ratio_generated * len(own)), lens, mk, tb,
                                     seen_gen)
            for cand, acc, s1, e1 in g:
                out.append((pg, ps, cand, acc, 0, "generated", "generated"))
            gen_stats[pg] = {"positives": len(own), "generated": len(g),
                             "draws": tries, "rejected": rej}
            log(f"  {pg} pos {len(own):>6,} | generated {len(g):>6,} "
                f"(draws {tries:,}, rejected {rej:,})")

        T = pd.DataFrame(out, columns=["pseudo_group", "pseudo", "peptide", "acc",
                                       "label", "source", "source_db"])
        T = T.drop_duplicates(["pseudo_group", "peptide"]).reset_index(drop=True)
        assert not T.peptide.isin(HOLD).any(), "held-out peptide leaked into training frame"
        # One accession per peptide, so a protein-grouped relation cannot straddle the split.
        canon = (T.sort_values("label", ascending=False)
                  .drop_duplicates("peptide").set_index("peptide").acc.to_dict())
        T["canon_acc"] = T.peptide.map(canon)
        upeps = sorted(T.peptide.unique())
        T["core_family"] = T.peptide.map(components(upeps))
        T["union_family"] = T.peptide.map(
            components(upeps, also_group={p: canon.get(p) or None for p in upeps}))
        # A representative allele NAME per groove, not a groove id: downstream code
        # selects on allele name, and an id here matches nothing without erroring.
        rep = {}
        for ps, pg in groups.items():
            cands = sorted(by_pseudo.get(ps, []))
            rep[pg] = next((x for x in (DQ25_ALLELE, DQ8_ALLELE) if x in cands),
                           cands[0] if cands else pg)
        T["allele"] = T.pseudo_group.map(rep)
        b = T.union_family.astype(str).map(split_bucket)
        T["split"] = np.where(b <= 6, "train", np.where(b == 7, "val", "test"))
        # These two assertions are TAUTOLOGICAL and are kept only as cheap regression
        # tripwires: `split` is a pure function of `union_family`, and `union_family` is
        # itself mapped from `peptide`, so neither can fail by construction. They prove
        # nothing about leakage -- the check below is the one that does.
        assert T.groupby("union_family").split.nunique().max() == 1
        straddle = int((T.groupby("peptide").split.nunique() > 1).sum())
        assert straddle == 0, f"{straddle} peptides straddle the split"
        # THE REAL CHECK. The split exists to break the 9-mer-core relation, so this
        # tests components(), which is the thing that can be wrong. A 9-mer
        # shared across train and test is the leak that matters.
        _cs = collections.defaultdict(set)
        for _pep, _sp in zip(T.peptide.values, T.split.values):
            for _i in range(max(1, len(_pep) - CORE + 1)):
                _cs[_pep[_i:_i + CORE]].add(_sp)
        n_cross = sum(1 for v in _cs.values() if len(v) > 1)
        n_cross_tt = sum(1 for v in _cs.values() if {"train", "test"} <= v)
        log(f"  9-mers spanning more than one split: {n_cross:,} (train&test: {n_cross_tt:,}) "
            f"of {len(_cs):,} distinct cores -- NON-tautological leak check")
        assert n_cross_tt == 0, (f"{n_cross_tt} 9-mer cores appear in BOTH train and test: "
                                 f"components() is not closing the relation (F96 leak)")
        T["length"] = T.peptide.str.len()

        g25, g8 = groups.get(P25), groups.get(P8)
        st = {
            "model": model, "allotype_def": defn,
            "rows": int(len(T)), "distinct_peptides": int(T.peptide.nunique()),
            "grooves": int(T.pseudo_group.nunique()),
            "positives": int((T.label == 1).sum()),
            "positives_lost_to_holdout": n_pos_lost,
            "positives_lost_to_length_filter": n_len_dropped,
            "pos_len_filter": a.pos_len_filter,
            "positives_before_holdout": n_before,
            "unlabelled_other_allotype": int((T.source == "other_allotype").sum()),
            "unlabelled_generated": int((T.source == "generated").sum()),
            "dq25_positives": int(((T.pseudo_group == g25) & (T.label == 1)).sum()),
            "dq8_positives": int(((T.pseudo_group == g8) & (T.label == 1)).sum()),
            "split": {k: int(v) for k, v in T.split.value_counts().items()},
            "union_families": int(T.union_family.nunique()),
            "cores_spanning_splits": n_cross,
            "cores_spanning_train_and_test": n_cross_tt,
            "largest_union_family_frac": float(
                T.drop_duplicates("peptide").union_family.value_counts().iloc[0]
                / T.peptide.nunique()),
            "generated_per_groove": gen_stats,
            "groove_map": {v: k for k, v in groups.items()},
            "peptide_list_md5": md5str("\n".join(sorted(T.peptide.unique()))),
        }
        # length matching, measured
        pl = T[T.label == 1].length.values
        gl = T[T.source == "generated"].length.values
        if len(gl) > 5:
            from scipy.stats import ks_2samp
            ks = ks_2samp(pl, gl)
            st["length_match"] = {
                "positives_mean": float(pl.mean()), "generated_mean": float(gl.mean()),
                "positives_median": float(np.median(pl)),
                "generated_median": float(np.median(gl)),
                "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                "positives_hist": {int(k): int(v) for k, v in
                                   zip(*np.unique(pl, return_counts=True))},
                "generated_hist": {int(k): int(v) for k, v in
                                   zip(*np.unique(gl, return_counts=True))}}
            log(f"  length match: positives mean {pl.mean():.2f} vs generated "
                f"{gl.mean():.2f} | KS D={ks.statistic:.4f} p={ks.pvalue:.3g}")
        p = f"{DATA}/dataset_{model}_{defn}.csv.gz"
        # mtime=0: gzip stamps the current time into its header by default, so two runs
        # over identical data produce different bytes and different checksums. Pinning it
        # makes the container a function of the content alone.
        T.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        log(f"  wrote {p}  rows {len(T):,}")
        return p, st

    paths, stats = [], {}
    for model in ("A", "B"):
        for defn in ("strict", "groove"):
            p, st = assemble(model, defn)
            paths.append(p)
            stats[f"{model}_{defn}"] = st
    REP["datasets"] = stats

    # 11. hold-out bookkeeping
    # How contaminated is the hold-out by near-duplicates of training peptides? Reported
    # for every build: an uncontaminated hold-out is what the evaluation rests on.
    for key, st in stats.items():
        T = pd.read_csv(f"{DATA}/dataset_{key.split('_')[0]}_{key.split('_')[1]}.csv.gz")
        tr = T[T.split == "train"]
        trcores = set()
        for p in tr.peptide.astype(str).unique():
            for i in range(max(1, len(p) - CORE + 1)):
                trcores.add(p[i:i + CORE])
        flag = {}
        for p in HB.peptide.unique():
            flag[p] = any(p[i:i + CORE] in trcores for i in range(max(1, len(p) - CORE + 1)))
        HB[f"shares9mer_train_{key}"] = HB.peptide.map(flag)
        n = int(HB[f"shares9mer_train_{key}"].sum())
        log(f"hold-out peptides sharing a 9-mer with {key} TRAIN positives+unlabelled: "
            f"{n:,}/{HB.peptide.nunique():,} = {100*n/HB.peptide.nunique():.1f}%")
        st["holdout_shares_9mer_with_train"] = n
    hb_path = f"{DATA}/heldout_ba.csv"
    HB.to_csv(hb_path, index=False)
    log(f"wrote {hb_path}  {len(HB):,} rows")

    # all peptides that stage 2 must embed: every training frame plus the hold-out
    need = set(HB.peptide)
    for p in paths:
        need |= set(pd.read_csv(p, usecols=["peptide"]).peptide.astype(str))
    need = sorted(x for x in need if is_canonical(x) and len(x) <= MAXLEN)
    ap_path = f"{DATA}/peptides_to_embed.txt"
    with open(ap_path, "w") as fh:
        fh.write("\n".join(need) + "\n")
    log(f"wrote {ap_path}  {len(need):,} distinct peptides (<= {MAXLEN} aa)")
    REP["peptides_to_embed"] = {"n": len(need), "md5_of_list": md5str("\n".join(need))}

    # grooves to embed, per (model, def)
    gp_path = f"{DATA}/grooves.tsv"
    rows = []
    for key, st in stats.items():
        for pg, ps in st["groove_map"].items():
            rows.append((key, pg, ps, ",".join(sorted(by_pseudo.get(ps, [])))[:4000]))
    pd.DataFrame(rows, columns=["dataset", "pseudo_group", "pseudo", "alleles"]
                 ).to_csv(gp_path, sep="\t", index=False)
    log(f"wrote {gp_path}")

    rep_path = f"{DATA}/s1_assembly_report.json"
    with open(rep_path, "w") as fh:
        json.dump(REP, fh, indent=1, sort_keys=True, default=str)
    log(f"wrote {rep_path}")

    write_stage("s1_assemble", paths + [hb_path, ap_path, gp_path, rep_path])
    print("S1_ASSEMBLE_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
