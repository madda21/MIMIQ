# Paper figures

Three scripts, one per figure in the manuscript. Each runs with no arguments and
writes both deliverables to `output/`:

```
python fig1_unlabelled_set.py     ->  output/Fig1.pdf  output/Fig1.tif
python fig2_architectures.py      ->  output/Fig2.pdf  output/Fig2.tif
python fig3_validation.py         ->  output/Fig3.pdf  output/Fig3.tif
```

Requires `matplotlib`, `numpy` and `pillow`. Nothing else, and nothing outside
this directory.

| file | figure | width x height | data inputs |
|---|---|---|---|
| `fig1_unlabelled_set.py` | construction of the unlabelled peptide set | 7.50 x 3.890 in | none (schematic) |
| `fig2_architectures.py` | the three model architectures, (A)-(C) | 7.50 x 4.352 in | none (schematic) |
| `fig3_validation.py` | validation of the three models, (A)-(D) | 7.50 x 6.965 in | all three files in `data/` |

Both outputs are written at exactly the declared size. The TIFF is 600 dpi, RGB,
LZW-compressed, with no alpha channel. Type is 8-12 pt at final size, which is
why the size is fixed rather than produced by a tight bounding box: a tight box
changes the final width and so changes the effective point size of every label.

## Figures 1 and 2 have no data inputs

They are schematics. Figure 1's coordinates and Figure 2's box positions are
layout constants, and Figure 2's dimension annotations (`7 x 256`, `1280 -> 64`)
are structural facts of the architectures. Neither figure displays a measured
quantity, so neither reads a data file. Every measured number in the paper's
figures appears in Figure 3, and all of them are read from `data/`.

## data/

Every input is committed here, trimmed to the columns its figure actually uses.
`_build_data.py` records how each was derived; it is not run by readers, because
its source paths exist only on the authors' machine.

| file | size | rows | source | source md5 |
|---|---|---|---|---|
| `cleavage_motif.csv` | 9,124 B | 320 | `snapshot_20261005/prefilter_v3_bg/cleavage_motif.csv` | `21f260f143ee18d0a2ee64a934de45c7` |
| `per_study_auc.csv` | 1,199 B | 27 | `snapshot_20261005/netmhc43_out/per_study_with_43.csv` | `c0955f939a1fdaf2383beaa9fbd5a7cd` |
| `paired_floors_all553.json` | 923 B | 3 | `rescreen_2026-10/allotype_eval_v1/pX_floors.json`, key `ALL553` | `ae0f206306df89b418b91567646bf84d` |

**`cleavage_motif.csv`** — per-residue log2 enrichment at the four positions
either side of each cleavage site, for the N- and C-terminal sites. Trimmed from
six columns to the four panel A reads (`site`, `position`, `aa`,
`log2_enrich`); the dropped `freq_top` and `freq_reference` are the raw
frequencies the ratio is formed from. The untrimmed file is also in the
repository at `reference/cleavage_motif.csv`, byte-identical to the source.

**`per_study_auc.csv`** — per-study ROC-AUC for the presentation model and three
comparators over 27 IEDB studies, with the peptide count `n` that sets the
point area in panel B. Trimmed from nine columns to six: the two
`*_5allele_matched` columns are a robustness check reported in the text, not
drawn, and `base` is unused. Column names follow the published deposit
(`mimiq-data/results/benchmark/per_study_auc.csv`), whose 27 rows are
value-identical to the source under the older names. **`data/per_study_auc.csv`
and the manuscript's S2 Table are the same 27 rows under different column
names, not two analyses** - a reader holding both should not read them as
independent results.

**`paired_floors_all553.json`** — the paired within-peptide AUC of the
groove-conditioned model against two null floors, on the 553-peptide
DQ2.5-only vs DQ8-only leaning contrast. Intervals are a cluster bootstrap over
9-mer-core families, resampled whole, `nboot` 2000. Trimmed from the source's
three peptide subsets and permutation statistics to the single `ALL553` key and
the three AUCs with their intervals, plus the sample sizes panel D's axis label
needs. **The source file ships in neither the Zenodo deposit nor the
repository**, which is why this trimmed copy exists: without it panel D would
not be reproducible by anyone outside the authors' machine.

## Determinism

Same inputs, same bytes out. Nothing samples, so there is no seed to record.
`style.save()` omits the PDF `CreationDate` and writes the TIFF through a
fixed-dpi buffer; three consecutive runs were checked to produce identical md5s
for all six files.

## Notes on the rebuild

- **Figure 2's connectors.** Each column distributes one uniform gap, computed
  from its own box heights and bounds, rather than placing boxes by hand. In the
  previous artwork panel C's last gap came out at 4 px against 22-23 px
  elsewhere, leaving no room for the final arrowhead to draw. The computed gap
  makes that failure impossible; each script run prints the gap it used.
- **No model code-names.** None appears in any script, data file or output.
- **Colour.** Panels B and C use the identical Okabe-Ito triple
  `#0072b2` / `#d55e00` / `#009e73`, so identity carries from the scatter to
  the bars; the MIMIQ bar is `#2f3b47`, distinct from all three. Simulated
  under protanopia, deuteranopia and tritanopia, the smallest separation
  between any two of the four in linear RGB is 0.20, 0.20 and 0.17
  respectively against 0.32 for normal vision. Tritanopia is the weakest case,
  where blue and bluish-green both tend toward teal; panel B carries marker
  shape as a second cue and panel C labels every bar on the axis, so neither
  relies on colour alone. Panel A is a blue-red diverging ramp
  (`#2a78d6` / `#f0efec` / `#e34948`) rather than red-green, for the same
  reason.
- **Panel D** is a bar plot anchored at 0.48 rather than 0.50, because the
  length-only floor's lower bound is 0.4920 and a 0.50 origin would clip it. The
  0.50 no-discrimination point is drawn as a dashed reference line.
