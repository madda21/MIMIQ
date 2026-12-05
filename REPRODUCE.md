# Reproducing the paper

Every figure, table and quoted number in the manuscript, the file that produces
it, the command that runs it, and what you should get back.

Rows are grouped by what a reader can actually do:

* **§2–§4** run from a clone of this repository and nothing else, except where a
  row says otherwise.
* **§5** needs a download (ESM-2) or a network service (the IEDB API).
* **§6** cannot be run by a reader at all. Those rows are listed with the
  reason rather than omitted, because what produced a shipped file is part of
  the record even when it cannot be re-run.
* **§7–§8** are the acceptance suite and the documentation.

Nothing in this document is aspirational: every command in §2–§4 that a reader
can run was run in this tree while writing it, and its output is what the row
promises; the rows that need something a reader does not have say so in the row
itself. The commands in §5–§6 are the ones that produced the published
artifacts.

---

## 1. Install

| what | file | command | expected |
|---|---|---|---|
| pinned dependency set | `requirements.txt` | `pip install -r requirements.txt` | scikit-learn 1.6.1, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, torch 2.5.1, transformers 4.46.0 |
| conda equivalent | `environment.yml` | `conda env create -f environment.yml` | the same set, plus `pytorch-cuda=12.1` |
| the package and its `mimiq` command | `pyproject.toml` | `pip install -e .` | `mimiq --list` prints 34 stages |
| container | `Dockerfile` | `docker build -t mimiq .` | an image with the pinned set |
| licence | `LICENSE` | — | MIT |

**The scikit-learn pin is load-bearing, for one reason only.**
`models/processing/prefilter_v3_model.pkl` is a pickled scikit-learn estimator
and will not unpickle under a different minor version — under 1.9.0 it raises
`ModuleNotFoundError: No module named '_loss'`. Everything else in the
repository is version-independent by construction, including the composition
floor, which used to depend on scikit-learn's `GroupKFold` tie-break and no
longer does (§4, `paired-floors`).

**The torch pin is a recommendation, not a requirement.** torch changed the
default of `torch.load(weights_only=...)` from `False` to `True` in 2.6, and the
checkpoints under `models/` carry numpy scalars in their metadata. Every site
that loads one passes `weights_only=False` explicitly -- these are the
repository's own checkpoints, shipped beside the code that loads them, so that
default's threat model does not apply. Verified: the suite and the full demo both
run green on torch 2.5.1 and on torch 2.15.0.

---

## 2. Figures

All three run with no arguments, read nothing outside `figures/`, and need only
matplotlib, numpy and pillow.

| paper artifact | file | command | expected output |
|---|---|---|---|
| **Figure 1** — construction of the unlabelled peptide set | `figures/fig1_unlabelled_set.py` | `cd figures && python fig1_unlabelled_set.py` | `output/Fig1.pdf`, `output/Fig1.tif` at 7.50 × 3.890 in |
| **Figure 2** — the three model architectures (A)–(C) | `figures/fig2_architectures.py` | `cd figures && python fig2_architectures.py` | `output/Fig2.pdf`, `output/Fig2.tif` at 7.50 × 4.352 in |
| **Figure 3** — validation of the three models (A)–(D) | `figures/fig3_validation.py` | `cd figures && python fig3_validation.py` | `output/Fig3.pdf`, `output/Fig3.tif` at 7.50 × 6.965 in |

Figures 1 and 2 are schematics and read no data. Figure 3 reads all three files
in `figures/data/`, which are committed:

| figure input | file | produced by |
|---|---|---|
| Figure 3A, the cleavage motif | `figures/data/cleavage_motif.csv` | `figures/data/_build_data.py` — §6 |
| Figure 3B/3C, per-study AUCs | `figures/data/per_study_auc.csv` | `figures/data/_build_data.py` — §6 |
| Figure 3D, the paired floors | `figures/data/paired_floors_all553.json` | `figures/data/_build_data.py` — §6 |

The TIFFs are 600 dpi RGB, LZW, no alpha, written at exactly the declared size
rather than by a tight bounding box: a tight box changes the final width and so
changes the effective point size of every label.

---

## 3. The screening pipeline

This is the runnable path. With this repository and ESM-2 (§5), ten of the
fourteen rows below run on the bundled 12-protein demo; `examples/run_full.sh`
runs six of them in sequence and checks four against their expected output, and
the other four (`shard`, `cut-depth`, `null`, `pathways-matched`) take demo
output as their input. The four that need something else -- the full-catalogue
tier for `merge`, the full-screen hits table for `annotate`, the Human Protein
Atlas tables for the two tolerance stages -- say so in the row.

| paper artifact | file | command | expected output |
|---|---|---|---|
| funnel stage 1 — 15-mer windows + processing scores | `mimiq/screen/tile_and_filter.py` | `mimiq tile FASTA models/processing/prefilter_v3_model.pkl OUTDIR --step 3` | `scores.npy`, `protein_index.csv`, `top_peptides.csv` |
| funnel stage 2 — the top-5% window cut | `mimiq/screen/cut.py` | `mimiq cut FASTA OUT/stage1/scores.npy OUT/windows.csv --index OUT/stage1/protein_index.csv --pct 5 --thr 0.9161748290061951` | `windows.csv`; the published threshold is that `--thr` |
| funnel stage 3 — dedup to unique peptides, GPU shards | `mimiq/screen/shard.py` | `mimiq shard OUT/windows.csv NONE OUT/shards 4` | `shard_01.csv` ... `shard_NN.csv` and a count manifest. Four positional arguments, no defaults: `TOP.csv {PRIOR.csv|NONE} OUTDIR NSHARDS` |
| funnel stage 5 — merged ranked table, holds `DQ_MIN` | `mimiq/screen/merge.py` | `mimiq merge <stage2_dir>` | the merged ranked table. The directory is required and the stage refuses any path not containing `uhgp_full_prefilter`, so this runs only against the full-catalogue tier -- §6 |
| the cut-depth / GPU-cost table | `mimiq/screen/cut_depth.py` | `mimiq cut-depth OUT/stage1/scores.npy OUT/cutdepth` | `cut_depth.json`. Two positional arguments, no defaults |
| presentation scores `dq`, `human_dq`, 5-seed mean logit | `mimiq/presentation/score.py` | `mimiq score-dq WINDOWS.csv models/presentation OUT.csv --batch-size 64` | `dq_scored.csv` with per-seed and mean logits |
| stage 6 — exact 9-mer matches, all seven registers, + the permutation null | `mimiq/screen/human_match.py` | `mimiq human-match DQ_SCORED.csv HUMAN.fasta OUTDIR` | `proteome_mimicry_hits.csv` and the null |
| stage 7 — `human_dq` for each matched host window | `mimiq/screen/human_score.py` | `mimiq human-score HITS.csv HUMAN.fasta models/presentation OUT.csv --max-run 3` | `hits_with_human_dq.csv` |
| stage 8 — the null comparison and `pathway_enrichment.csv` | `mimiq/screen/null_and_pathways.py` | `mimiq null CANDIDATES.csv HUMAN.fasta HITS.csv models/presentation OUTDIR` | the null comparison and `pathway_enrichment.csv` |
| stage 8 — pathway enrichment against a matched background | `mimiq/screen/pathways_matched.py` | `mimiq pathways-matched HITS.csv OUTDIR` | `pathway_enrichment.csv` (matched background; needs UniProt once, then cached) |
| stage 9 — mimicry regions | `mimiq/screen/annotate.py` | `mimiq annotate HITS.csv OUTDIR` | `mimicry_regions.csv`, `pathway_enrichment.csv`. `HITS.csv` must be the full-screen mismatch-tolerant table: it needs `n_mismatch`, `human_peptide` and `n_strains`, none of which stage 7 writes at demo scale, so this stage does not run on `examples/run_full.sh` output -- §6 |
| the per-candidate allotype call | `mimiq/allotype/score.py` | `mimiq score-allotype HITS.csv OUT.csv --batch 64` | per-arm scores and `d_A_groove` |
| the thymic partition and the danger-zone call | `mimiq/screen/tolerance_thymic.py` | `mimiq tolerance-thymic HITS HPA CONSENSUS OUTDIR` | the thymic partition. Needs the HPA tables, §5 |
| specificity composition, organ enrichment, the shortlist | `mimiq/screen/tolerance_tissue.py` | `mimiq tolerance-tissue HITS HPA OUTDIR` | the three tissue products. Needs the HPA tables, §5 |

**`pathway_enrichment.csv` is filed under `results/tolerance/` in the data
deposit, but it is a screen-stage product.** Two different files have carried
that name. The one in the deposit was produced by stage 8
(`null_and_pathways.py`), matched on all eight columns in order, `min k = 3` and
`min n_bg = 5`. `pathways_matched.py` is the matched-background variant and
writes the same filename into a directory you choose. The deposit's own README
describes the file correctly; only its directory is misleading. A published
deposit version is immutable, so this is not fixed here; it is on the worklist
for the next deposit version.

**The published screen is cluster-scale and is not reproducible on one
machine** — see §6.

---

## 4. The quantitative results

| paper artifact | file | command | expected output |
|---|---|---|---|
| **Figure 3D** and the floors it draws | `mimiq/allotype/paired_floors.py` | `mimiq paired-floors` | `results/paired_floors.json`. Values below. **Takes about eight minutes and prints nothing until the first subset finishes** -- that pause is expected, not a hang |
| the published allotype cutoffs, the four-class call, the 8×8 sweep | `mimiq/allotype/allotype_cutoffs.py` | `mimiq allotype-cutoffs` | five files in `results/`, incl. `allotype_cutoffs_report.json`. The deposit's `by_cutoff.csv` q0.950/q0.975/q0.990 are three points of this grid |
| the pooling ablation reported in Methods | `mimiq/presentation/model.py` | `mimiq pooling-ablation DATASET.csv RESIDUE_DIR OUTDIR` | `pooling_ablation.tsv`, `model_pool_<head>.pt`. Needs the presentation training table and residue embeddings, which are not in the repository -- see the `mimiq/presentation/train.py` row in §6 |

### What `mimiq paired-floors` prints

Every number the manuscript quotes from this analysis, for the ALL553 set:

| quantity | expected |
|---|---|
| model paired AUC | `0.7602220685`, CI [0.6835, 0.8136] |
| composition floor, published | `0.6267338803`, CI [0.5597, 0.7019] |
| length-only floor | `0.5322559388`, CI [0.4920, 0.5674] |
| margin over composition | `+0.1334881882`, CI [+0.0391, +0.2060], bootstrap p = 0.0040 |
| margin over length | `+0.2279661296`, CI [+0.1404, +0.2988], bootstrap p = 0.0000 |
| ILR sensitivity, floor | `0.6963856216`, CI [0.6211, 0.7495] |
| ILR sensitivity, margin | `+0.0638364469`, CI [−0.0154, +0.1400], bootstrap p = 0.1040 |
| fold lottery, 200 relabellings | mean 0.5863, sd 0.0281, range [0.5156, 0.6593] |
| Kish effective n | 25.6014 families of 293 nominal |

The script prints a `HANDSHAKE` line per published value and exits non-zero if
any of the three fails to reproduce.

**It takes about eight minutes**, almost all of it in the resampling: 10,000
sign-flip permutations for each of three margins on each of three subsets, plus
the 200-draw fold lottery refitting the floor twice per draw. Nothing is printed
until the first subset is complete.

**The composition floor no longer depends on the installed scikit-learn.** It is
an out-of-fold quantity, so it depends on which families land in which fold.
`GroupKFold` deals families largest-first into the lightest fold, and 287 of the
293 families share a size with another, so almost the whole ordering is ties —
broken by an `argsort` whose sort kind sklearn changed between 1.6.1 (default
quicksort) and 1.9.0 (`kind="stable"`). That one word moves the floor from
0.6267338803 to 0.5765543145. `paired_floors.py` now implements the algorithm
in-repo with the sort kind named explicitly, and checks the resulting fold
vector against a recorded md5, so the published value reproduces on any
scikit-learn and a future change fails loudly instead of silently. Verified:
under scikit-learn 1.6.1 with numpy 2.5.4 and under scikit-learn 1.9.0 with
numpy 2.5.1, all three subsets give the same fold md5, the same fold sizes and
the same four floors to ten decimals.

**Read the composition floor as a point from a spread.** The quicksort tie
order is not privileged; every largest-first order is as defensible. The fold
lottery measures that freedom: over 200 assignments drawn by breaking size ties
at random, the floor has sd 0.0281 and spans [0.5156, 0.6593], and the published
0.6267338803 is a +1.44 sd draw. The ILR form is better conditioned (8.05 vs
1.7 × 10¹⁶) and roughly halves the lottery sd (0.0143); it is reported as the
sensitivity analysis, and under it the margin over the floor does not clear zero.
Both numbers are in the manuscript and both come out of this one command.

### The 27-study benchmark

| paper artifact | file | command | expected output |
|---|---|---|---|
| the independent benchmark set | `mimiq/benchmark/build.py` | `mimiq bench-build INDEPENDENT.csv OUTDIR` | the benchmark set |
| **`per_study_with_43.csv` — the source of Figure 3B and 3C** | `mimiq/benchmark/compare_43.py` | `mimiq bench-compare` | the four-way per-study comparison, 27 studies |

The comparator score sets it consumes all need the IEDB API — §5.

---

## 5. Rows that need a download or a network service

| paper artifact | file | command | what it needs |
|---|---|---|---|
| ESM-2 650M, for every stage that embeds a peptide | `scripts/download_esm2.sh` | `scripts/download_esm2.sh` then `export MIMIQ_ESM2_DIR=$PWD/esm2_t33_650M_UR50D_08e4846e` | 2.43 GiB. Revision `08e4846e` is pinned and verified by the suite |
| NetMHCIIpan-4.1 scores | `mimiq/benchmark/netmhciipan41.py` | `mimiq bench-netmhciipan41 BENCHMARK.csv OUTDIR` | the IEDB API |
| NetMHCIIpan-4.3 scores | `mimiq/benchmark/netmhciipan43.py` | `mimiq bench-netmhciipan43 BENCHMARK.csv OUTDIR` | the IEDB API |
| which NetMHCIIpan build the API serves | `mimiq/benchmark/probe_api_version.py` | `mimiq bench-api-version` | the IEDB API. Run this first: the API serves whichever build it currently hosts, not a pinned one |
| MixMHC2pred scores | `mimiq/benchmark/mixmhc2pred.py` | `mimiq bench-mixmhc2pred INDEP_DIR TOOLS_DIR OUTDIR` | a local MixMHC2pred install |
| the thymic and tissue tolerance rows (§3) | `mimiq/screen/tolerance_{thymic,tissue}.py` | see §3 | the Human Protein Atlas tables |

**The benchmark comparator numbers are a record, not a repeatable measurement.**
The IEDB API serves a moving target: the drop from NetMHCIIpan-4.1 to 4.3 on the
cross-allotype metric is large, which is why `cross_allele.py` queries 4.0 and
4.2 as well. A rerun today may not return the published values, and
`bench-api-version` is how you find out what you are actually querying.

---

## 6. Rows a reader cannot run, and why

These are not omitted. Each produced something the repository ships, and the
code is here so that provenance can be checked.

| paper artifact | file | why not | what ships instead |
|---|---|---|---|
| the three deployed allotype checkpoints | `mimiq/allotype/train.py` | needs `$MIMIQ_ALLOTYPE_ROOT`, the authors' workspace. Exits 69 | `models/allotype/A_groove_s2026100{6,7,8}.pt` |
| the allotype training table, `heldout_ba.csv`, `grooves.tsv` | `mimiq/allotype/assemble.py` | same workspace. Exits 69 | `reference/heldout_ba.csv`, `reference/grooves.tsv` |
| the allotype ESM-2 embeddings | `mimiq/allotype/embed.py` | same workspace. Exits 69 | `reference/groove_esm2_mean.npy`, `reference/groove_keys.txt` |
| **the held-out mean-logit ensemble** | `mimiq/allotype/heldout_ensemble.py` | same workspace. Exits 69. Its inputs are the three per-seed held-out score files, which are not in the repository | `reference/heldout_ensemble_A_groove.csv.gz`, which is what `mimiq allotype-cutoffs` reads |
| the five presentation checkpoints, held-out ROC-AUC over five seeds | `mimiq/presentation/train.py` | needs the training table and residue embeddings, which are Zenodo-sized, and a GPU | `models/presentation/model_cnn9_seed{1..5}.pt` |
| the presentation train/val/test split | `mimiq/presentation/split.py` | needs the training table (Zenodo) | the split is baked into the shipped checkpoints |
| the residue embeddings | `mimiq/presentation/embed.py` | needs the training table and ESM-2; output is Zenodo-sized | — |
| the deployed processing model and the feature-variant sweep | `mimiq/processing/train.py` | needs the first-generation feature directory | `models/processing/prefilter_v3_model.pkl` |
| the processing model's training table | `mimiq/processing/build_dataset.py` | needs the DR/DP eluted-ligand set (Zenodo) and a sequence cache | — |
| the first-generation featuriser the sweep measures against | `mimiq/processing/_v1_features.py` | imported by `train.py`; not a stage | — |
| **held-out screening recall of the processing model** | `mimiq/processing/evaluate.py` | two reasons. It expects a first-generation pickle holding `kmer_index` and `k_values`; the shipped `prefilter_v3_model.pkl` is the v3 featurisation and has neither, so `mimiq eval-processing models/processing/prefilter_v3_model.pkl OUTDIR` raises `KeyError: 'kmer_index'`. It also reads the DQ ligand set, the sequence caches and the training table from the data directory, not from arguments | the recall table in the manuscript |
| **the cross-allotype comparison quoted in Results** | `mimiq/benchmark/cross_allele.py` | its input `xallele_out/cross_allele_scores.csv` is the scored ligand set from the original benchmark run and is not in the repository. Returns 69 with an explanation | the published table in the manuscript |
| **the figure data tables** | `figures/data/_build_data.py` | its source paths are in the authors' workspace | the three files in `figures/data/`, committed, trimmed to the columns each figure uses |
| **the full catalogue screen** | §3 stages at scale | the published screen tiled a whole catalogue across a GPU cluster; `shard`/`merge` exist to partition that work. One machine cannot repeat it | the demo in `examples/run_full.sh` runs the identical code path at 12-protein scale |

---

## 7. Acceptance

| what | file | command | expected |
|---|---|---|---|
| the unit and consistency suite | `tests/test_smoke.py` | `pytest tests/` | 9 tests: 8 pass, 1 skips without the splits archive. ~18 s |
| the numeric comparator | `tests/compare_output.py` | used by the demos | per-column max deviation, exit 1 on any failure |
| Model 1 only, CPU, no download | `examples/run_smoke.sh` | `examples/run_smoke.sh` | `top_peptides.csv` matching `tests/golden/smoke_top_peptides.csv` at atol 1e-6 |
| all three models end to end | `examples/run_full.sh` | `MIMIQ_ESM2_DIR=... examples/run_full.sh` | four stages checked; see below |
| continuous integration | `.github/workflows/ci.yml` | on push | installs the pins, asserts scikit-learn 1.6.1, the 34-stage table and the ESM-2 digest table, then runs `run_smoke.sh` and `pytest tests` |
| the fixtures and their tolerances | `tests/golden/README.md` | — | documents every fixture, its row count, its producing stage and its spec |
| demo input provenance | `examples/PROVENANCE.md` | — | where the 12 microbial and 9 human demo proteins come from |

`run_full.sh` now checks four stages, not one. Each comparison runs even if an
earlier one fails, because which stage first diverges is the diagnostic:

| stage | observed | expected | spec |
|---|---|---|---|
| 2 `screen.cut` | `windows.csv` | `tests/golden/full_windows.csv` | `smoke.json` |
| 3 `presentation.score` | `dq_scored.csv` | `tests/golden/full_dq_scored.csv` | `dq_scored.json` |
| 5 `screen.human_score` | `hits_with_human_dq.csv` | `tests/golden/full_hits_with_human_dq.csv` | `full.json` |
| 6 `allotype.score` | `allotype_scored.csv` | `tests/golden/full_allotype_scored.csv` | `full.json` |

Expect non-zero deviations across hardware: Models 2 and 3 run float inference
through ESM-2 and the reduction order depends on the backend. Every tolerance
was measured on a CPU-vs-A100 comparison, not chosen, and each sits far below
the decision threshold it protects — atol 0.05 against a presentability gate of
20.0, atol 0.01 against an allotype threshold of 0.4256.

---

## 8. Documentation

| what | file |
|---|---|
| the front page and the quick start | `README.md` |
| this document | `REPRODUCE.md` |
| how to run the figure scripts, and what each reads | `figures/README.md` |
| the golden fixtures and how their tolerances were measured | `tests/golden/README.md` |
| the demo inputs' provenance | `examples/PROVENANCE.md` |
| licence | `LICENSE` |
| how to cite | `CITATION.cff` |

---

## 9. Environment variables

Every directory resolves relative to the installed package, so a clone works
wherever it is unpacked. These override the defaults; the tests and demos use
them to redirect output.

| variable | default | used for |
|---|---|---|
| `MIMIQ_ROOT` | the directory above the package | the repository root |
| `MIMIQ_REFERENCE` | `<root>/reference` | the shipped run-time tables |
| `MIMIQ_MODELS` | `<root>/models` | the shipped weights |
| `MIMIQ_RESULTS` | `<root>/results` | where stages write |
| `MIMIQ_ESM2_DIR` | unset | the ESM-2 650M directory, revision `08e4846e` |
| `MIMIQ_ALLOTYPE_ROOT` | unset | the authors' workspace. Unset is normal; the four stages that need it exit 69 |
| `MIMIQ_SEQ_CACHE` | unset | an optional sequence cache for the processing dataset build |
| `MIMIQ_FIGURE_WORKSPACE` | unset | the workspace `figures/data/_build_data.py` derives the committed figure inputs from. Unset is normal; it stops with an explanation |
