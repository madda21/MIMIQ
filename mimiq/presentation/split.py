#!/usr/bin/env python3
r"""Write the presentation model's train/val/test split, grouped by source
protein. CPU only.

Usage:
    mimiq split POSITIVES_CSV NEGATIVES_CSV OUTPUT_CSV [options]

    --train-frac F   protein fraction assigned to train (default 0.7)
    --val-frac F     protein fraction assigned to val (default 0.15)
    --test-frac F    protein fraction assigned to test (default 0.15)
    --seed N         RNG seed for the protein shuffle (default 42)

Example:
    mimiq split positives_unique.csv negatives_unique.csv \
        dataset_split.csv --seed 42

Both inputs need peptide and uniprot_id columns. Positives are labelled 1 and
negatives 0; the fractions are over proteins, not rows, so the row counts
come out uneven and the run prints the realised sizes and label balance.

Writes OUTPUT_CSV with the header:
    peptide,uniprot_id,label,split

Proteins are assigned whole, so no protein appears on two sides and an
overlapping peptide pair cannot straddle the split. A peptide seen under two
proteins keeps the split of its first occurrence and the duplicate rows are
dropped, so the output can be shorter than the inputs combined.
"""
import argparse
import csv
import random
import sys
from collections import defaultdict


def load_rows(path, label_value, peptide_col="peptide", protein_col="uniprot_id"):
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({
                "peptide": row[peptide_col].strip().upper(),
                "uniprot_id": row[protein_col],
                "label": label_value,
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("positives_csv")
    ap.add_argument("negatives_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6, "fractions must sum to 1"
    random.seed(args.seed)

    pos_rows = load_rows(args.positives_csv, 1)
    neg_rows = load_rows(args.negatives_csv, 0)
    print(f"Loaded {len(pos_rows)} positives, {len(neg_rows)} negatives", file=sys.stderr)

    all_rows = pos_rows + neg_rows

    # 1. Group all rows (both labels) by protein
    protein_to_rows = defaultdict(list)
    for row in all_rows:
        protein_to_rows[row["uniprot_id"]].append(row)

    proteins = list(protein_to_rows.keys())
    random.shuffle(proteins)

    n_proteins = len(proteins)
    n_train = int(n_proteins * args.train_frac)
    n_val = int(n_proteins * args.val_frac)
    # remainder goes to test, so rounding doesn't drop proteins

    train_proteins = set(proteins[:n_train])
    val_proteins = set(proteins[n_train:n_train + n_val])
    test_proteins = set(proteins[n_train + n_val:])

    print(f"Proteins -> train: {len(train_proteins)}, val: {len(val_proteins)}, test: {len(test_proteins)}", file=sys.stderr)

    def assign_split(uid):
        if uid in train_proteins:
            return "train"
        if uid in val_proteins:
            return "val"
        return "test"

    for row in all_rows:
        row["split"] = assign_split(row["uniprot_id"])

    # 2. Safety pass: same peptide string appearing in >1 split (e.g. identical
    #    peptide sampled from two different proteins that landed in different
    #    splits) -- resolve by keeping it only in whichever split it FIRST
    #    appears in (deterministic given the shuffle seed), dropping the rest.
    peptide_to_splits = defaultdict(set)
    for row in all_rows:
        peptide_to_splits[row["peptide"]].add(row["split"])

    conflicting_peptides = {p for p, splits in peptide_to_splits.items() if len(splits) > 1}
    print(f"Peptides found in more than one split (will be resolved): {len(conflicting_peptides)}", file=sys.stderr)

    kept_rows = []
    seen_conflict_assigned = {}
    for row in all_rows:
        pep = row["peptide"]
        if pep in conflicting_peptides:
            if pep not in seen_conflict_assigned:
                seen_conflict_assigned[pep] = row["split"]  # keep first occurrence's split
                kept_rows.append(row)
            # else: drop this duplicate-in-another-split row
        else:
            kept_rows.append(row)

    print(f"Final row count after conflict resolution: {len(kept_rows)}", file=sys.stderr)

    # 3. Report final split sizes + label balance
    counts = defaultdict(lambda: defaultdict(int))
    for row in kept_rows:
        counts[row["split"]][row["label"]] += 1
    for split in ("train", "val", "test"):
        pos_n = counts[split][1]
        neg_n = counts[split][0]
        print(f"  {split}: {pos_n} positives, {neg_n} negatives, ratio 1:{neg_n/max(pos_n,1):.2f}", file=sys.stderr)

    # 4. Write combined dataset
    with open(args.output_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["peptide", "uniprot_id", "label", "split"])
        writer.writeheader()
        writer.writerows(kept_rows)
    print(f"Wrote {len(kept_rows)} rows -> {args.output_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
