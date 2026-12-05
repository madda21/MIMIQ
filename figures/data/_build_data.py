#!/usr/bin/env python3
"""Derive the committed figure inputs from the authors' workspace.

NOT run by readers: the source paths exist only on the authors' machine. It is
committed so the derivation of every file in this directory is on the record.
Each output carries only the columns its figure actually reads.

The workspace root is read from MIMIQ_FIGURE_WORKSPACE rather than written in
here, so this file names no absolute path outside the repository. Unset -- the
normal case -- every source path below is relative and absent, and the script
says so and stops instead of failing on a path a reader cannot have. The three
outputs it would write are already committed next to it, so nothing is lost.
"""
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get("MIMIQ_FIGURE_WORKSPACE", "")

SRC_MOTIF = f"{WS}/snapshot_20261005/prefilter_v3_bg/cleavage_motif.csv"
SRC_BENCH = f"{WS}/snapshot_20261005/netmhc43_out/per_study_with_43.csv"
SRC_FLOOR = f"{WS}/rescreen_2026-10/allotype_eval_v1/pX_floors.json"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def motif():
    keep = ["site", "position", "aa", "log2_enrich"]
    rows = list(csv.DictReader(open(SRC_MOTIF)))
    out = os.path.join(HERE, "cleavage_motif.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keep)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keep})
    return out, len(rows)


def bench():
    # Published deposit column names (mimiq-data/results/benchmark/per_study_auc.csv),
    # which are the names an outside reader will have seen.
    rename = {"pubmed_id": "pubmed_id", "n": "n",
              "cnn9 (ours)": "presentation_model",
              "MixMHC2pred (5)": "mixmhc2pred_5allele",
              "NetMHCIIpan-4.1 (8)": "netmhciipan41_8allele",
              "NetMHCIIpan-4.3 (8)": "netmhciipan43_8allele"}
    rows = list(csv.DictReader(open(SRC_BENCH)))
    out = os.path.join(HERE, "per_study_auc.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rename.values()))
        w.writeheader()
        for r in rows:
            w.writerow({v: r[k] for k, v in rename.items()})
    return out, len(rows)


def floors():
    d = json.load(open(SRC_FLOOR))["ALL553"]
    src = d["auc"]
    out = os.path.join(HERE, "paired_floors_all553.json")
    obj = {
        "_provenance": {
            "from": "rescreen_2026-10/allotype_eval_v1/pX_floors.json",
            "key": "ALL553",
            "source_md5": md5(SRC_FLOOR),
            "label_note": ("Row labels follow the manuscript: the Figure 3 "
                           "caption at main.tex:674 reads 'for the "
                           "allotype-resolved model', and 'allotype-resolved' "
                           "carries the Methods heading, Table 1's caption and "
                           "Figure 2 panel C. The source JSON's own key for "
                           "this row is 'Model A groove d'."),
            "note": ("Paired within-peptide AUC on the DQ2.5-only vs DQ8-only "
                     "leaning contrast. Intervals are cluster bootstrap over "
                     "9-mer-core families, resampled whole."),
        },
        "n_peptides": d["n"],
        "n_dq25_only": d["n_dq25_only"],
        "n_dq8_only": d["n_dq8_only"],
        "n_families": d["families"],
        "kish_n_eff": d["kish_n_eff"],
        "nboot": src["Model A groove d"]["nboot_used"],
        "rows": [
            {"label": "Allotype-resolved model",
             "auc": src["Model A groove d"]["value"],
             "lo": src["Model A groove d"]["lo"],
             "hi": src["Model A groove d"]["hi"],
             "kind": "model"},
            {"label": "Composition-only floor",
             "auc": src["composition (20 aa) floor"]["value"],
             "lo": src["composition (20 aa) floor"]["lo"],
             "hi": src["composition (20 aa) floor"]["hi"],
             "kind": "floor"},
            {"label": "Length-only floor",
             "auc": src["length-only floor"]["value"],
             "lo": src["length-only floor"]["lo"],
             "hi": src["length-only floor"]["hi"],
             "kind": "floor"},
        ],
    }
    with open(out, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")
    return out, len(obj["rows"])


if __name__ == "__main__":
    if not WS:
        sys.exit(
            "_build_data.py: MIMIQ_FIGURE_WORKSPACE is unset.\n"
            "\n"
            "This script derives the three committed files in this directory from\n"
            "the authors' workspace, which exists only on their machine. It is in\n"
            "the repository so that the provenance of those files is on the record,\n"
            "not so that a reader can re-run it.\n"
            "\n"
            "The files it would write are already here and are what\n"
            "fig3_validation.py reads:\n"
            "    cleavage_motif.csv  per_study_auc.csv  paired_floors_all553.json\n"
            "\n"
            "To regenerate them you need that workspace; point\n"
            "MIMIQ_FIGURE_WORKSPACE at its root.")
    for fn, src in ((motif, SRC_MOTIF), (bench, SRC_BENCH), (floors, SRC_FLOOR)):
        out, n = fn()
        print(f"{os.path.basename(out):28s} {n:4d} rows  "
              f"{os.path.getsize(out):>7,} B  md5 {md5(out)}")
        print(f"    from {src}")
        print(f"    src md5 {md5(src)}")
