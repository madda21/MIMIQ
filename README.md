# MIMIQ

**Modelled Immunopeptidome Mimicry In HLA-DQ.** A pipeline of three models that screens a
source proteome against a host proteome and returns peptide pairs that share sequence and
are predicted to be presented on both sides.

[![CI](https://github.com/madda21/MIMIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/madda21/MIMIQ/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

| | Model | Objective | Command |
|---|---|---|---|
| 1 | **EndoSnip** | predict whether a window is excised and loaded onto class II | `mimiq tile` |
| 2 | **PanQ** | predict whether HLA-DQ presents a peptide | `mimiq score-dq` |
| 3 | **GrooveQ** | predict which DQ allotype presents it | `mimiq score-allotype` |

The paper calls these the processing model, the HLA-DQ presentation model and the
allotype-resolved model.

Each model is usable on its own.

Training data, the full screen output and the benchmark scores are deposited at Zenodo as the
dataset underlying the findings, DOI
[10.5281/zenodo.24835433](https://doi.org/10.5281/zenodo.24835433), CC BY 4.0.

## Repository layout

```
mimiq/          the package. One CLI entry point, every stage registered in cli.py
  cli.py        34 stages, each mapped to the module behind it
  esm2.py       the only place ESM-2 is loaded, at one pinned revision
  losses.py     NNPULoss, nnpu, nnpu2, lee_liu
  paths.py      path resolution relative to the repository root
  processing/   EndoSnip
  presentation/ PanQ, and the pooling ablation that chose its head
  allotype/     GrooveQ, the published cutoffs, and the Figure 3D floors
  screen/       runs the three in order over a proteome pair
  benchmark/    how NetMHCIIpan and MixMHC2pred were run. Not needed to run the pipeline
figures/        the three figure scripts, their shared style, and the data they read
models/         the nine trained models, 102 MiB
reference/      eleven tables the models read at run time, 33 MiB
examples/       both demos and their inputs
tests/          the test suite, and tests/golden/, the frozen outputs
scripts/        download_esm2.sh
```

## Install

```bash
git clone https://github.com/madda21/MIMIQ.git
cd MIMIQ
pip install -e .
```

Python 3.9 or later for `pip install -e .`; 3.12 or later for the exact versions in
`requirements.txt`, which is what the published runs used (`numpy==2.5.4` and
`scipy==1.18.1` both require 3.12). `environment.yml` is the conda equivalent, and
`Dockerfile` builds the same environment from scratch. To run the test suite as well,
install with `pip install -e '.[test]'` and run `pytest tests/`.

Of the pins, only `scikit-learn==1.6.1` is binding:
`models/processing/prefilter_v3_model.pkl` needs a top-level `_loss` module, which
resolves under 1.6.1 and not under 1.9.0, where loading raises `ModuleNotFoundError`.
`torch==2.5.1` is just what the published runs used -- every checkpoint load passes
`weights_only=False` explicitly, and the suite and full demo pass on torch 2.15.0 too.

## Check your install

```bash
bash examples/run_smoke.sh
```

This runs EndoSnip over the bundled example proteins. It ends:

```
rows 800   numeric columns 1   worst column 'score' at 0.000e+00

PASS -- every column agrees within tolerance.
```

## Run all three models

PanQ and GrooveQ need ESM-2 650M, 2.43 GiB. The demo exits immediately if `MIMIQ_ESM2_DIR` is not set, so export it:

```bash
bash scripts/download_esm2.sh
export MIMIQ_ESM2_DIR=$PWD/esm2_t33_650M_UR50D_08e4846e
bash examples/run_full.sh            # optional: an output directory
```

About ten minutes on a CPU, most of it loading ESM-2 once per scoring stage. It checks
four of its six stages against frozen output and ends:

```
rows 30   numeric columns 13   worst column 'start' at 0.000e+00

PASS -- every column agrees within tolerance.
    PASS  stage 6  allotype.score

All four stages match their expected output.
```

## Run all stages of MIMIQ

`examples/run_full.sh` is the published pipeline at demo scale. These are its six stages
with real arguments.

```bash
OUT=myrun            # any directory you like
mkdir -p "$OUT"

# 1. EndoSnip: tile into 15-mers and score endosomal-lysosomal processing
mimiq tile examples/demo_bacterial.faa \
    models/processing/prefilter_v3_model.pkl \
    $OUT/stage1 --step 3 --workers 1

# 2. Keep the windows above the threshold. --thr overrides --pct; the value is the
#    one derived from the full catalogue run, passed explicitly so the cut is reproducible
mimiq cut examples/demo_bacterial.faa $OUT/stage1/scores.npy $OUT/windows.csv \
    --index $OUT/stage1/protein_index.csv --pct 5 --thr 0.9161748290061951 --workers 1

# 3. PanQ: presentation score for the source peptides
mimiq score-dq $OUT/windows.csv models/presentation $OUT/dq_scored.csv \
    --batch-size 64

# 4. Exact 9-mer core matches against the host proteome
mimiq human-match $OUT/dq_scored.csv examples/demo_human.fasta $OUT/match \
    --workers 1 --null-reps 1

# 5. PanQ again: score the matched host windows, and filter low complexity
mimiq human-score $OUT/match/proteome_mimicry_hits.csv examples/demo_human.fasta \
    models/presentation $OUT/hits_with_human_dq.csv --max-run 3 --batch-size 64

# 6. GrooveQ: allotype resolved score for DQ2.5 and DQ8
mimiq score-allotype $OUT/hits_with_human_dq.csv $OUT/allotype_scored.csv \
    --batch 64 --report-json $OUT/allotype_report.json
```

All six run from a fresh clone with nothing but the ESM-2 download.

`mimiq --list` shows all 34 stages and the module behind each. For the 22 stages that
take arguments, `mimiq <stage> --help` is that module's own help. The other twelve take
none: five exit 69 because they need the authors' workspace, which is not in the
repository, four ignore `--help` and run, and three exit 1 at once -- `shard` and
`cut-depth` print their usage, `merge` refuses the argument.

## Run it on your own data

Swap the two inputs in the block above: `examples/demo_bacterial.faa` becomes your source
proteome, and `examples/demo_human.fasta` becomes the host proteome you are matching
against.

Raise the demo settings. `--workers 1`, `--batch-size 64` and `--null-reps 1` are
sized for twelve proteins. On a real proteome, set `--workers` to the cores you have,
raise `--batch-size` as far as memory allows, and raise `--null-reps`, since the null is
what separates a real signal from the chance matches that grow with the size of the host
proteome you search.

The three models are also independent. Run `mimiq tile` alone for an endosomal-lysosomal
processing filter over a proteome. Run `mimiq score-dq` alone for DQ scores on a peptide
list you already have; it needs no proteome. Run `mimiq score-allotype` alone to ask which
allotype favours a peptide.

## Outputs

A run writes ten files into your output directory. Two matter: `hits_with_human_dq.csv`,
the matches with both sides scored, and `allotype_scored.csv`, the same rows with
GrooveQ's scores added.
 
One row is one match, not one peptide. A 15-mer sharing several distinct 9-mer cores
with the host proteome appears once per core, so the demo gives 30 rows over 13 peptides.
 
Most column names explain themselves. The ones that do not: `dq` is PanQ's score for the
source peptide and `human_dq` for the host window, both mean logits over five seeds; `pf`
is EndoSnip's score; `rep` is the source protein accession; `bact_core` is the matched
9-mer; `d_A_groove` is the difference between the two allotype arms, which is the allotype
call. `human_uniprot` is the first host protein containing that 9-mer in file order, not
necessarily the only one.
 
The candidate set is this file filtered on `dq >= 20` and `human_dq >= 20`. No single
stage applies that filter; it happens when full catalogue results are merged, where the
threshold lives as `DQ_MIN` in `mimiq/screen/merge.py`.
