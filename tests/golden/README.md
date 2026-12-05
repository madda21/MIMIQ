# Expected outputs, and how the tolerances were chosen

## Why these are compared numerically and not with `diff`

Models 2 and 3 push peptides through frozen ESM-2 650M. Floating-point
reductions inside a convolution or a matmul are not associative, and the order
depends on the backend, so the same input gives bit-different answers on CPU
and GPU. A byte comparison of a golden file therefore fails on other people's
hardware while saying nothing about whether their install is correct.

`tests/compare_output.py` compares key columns exactly, string columns exactly,
and numeric columns with a tolerance, and it always prints the maximum absolute
deviation per column. It exits 0 on agreement and 1 on any failure.

## The measurement the tolerances come from

The full demo was run twice, from the same inputs, the same weights and the
same pinned ESM-2 revision `08e4846e537177426273712802403f7ba8261b6c`:

| | CPU run | GPU run |
|---|---|---|
| node | AMD Rome, 16 cores | NVIDIA **A100-SXM4-40GB** |
| torch | 2.5.1+cu121, `cuda=False` | 2.5.1+cu121, `cuda=True` |
| TF32 | n/a | `cudnn.allow_tf32=True`, `matmul.allow_tf32=False`, `cudnn.deterministic=True` |
| other | scikit-learn 1.6.1, transformers 4.46.0, numpy 2.0.2, pandas 2.3.3, scipy 1.13.1 | same |

**That table is a record of where the tolerances were measured, not a pin list.**
`requirements.txt` is the authority for what to install; its numpy, pandas and
scipy pins have since moved to 2.5.4, 3.0.6 and 1.18.1.

**The two runs selected exactly the same peptides.** Key sets were identical in
every output file: 800 top windows, 101 retained windows, 13 matched peptides
over 30 matches. No candidate appeared or disappeared. Only low-order bits of
the float columns moved.

### Observed maximum absolute deviation, CPU vs A100

| quantity | max abs deviation | value range | note |
|---|---|---|---|
| Model 1 `prefilter_score` / `pf` | **0** | 0.917 – 0.992 | bit-exact; scikit-learn runs on CPU in both |
| `scores.npy`, `top_peptides.csv`, `windows.csv` | **0** (identical md5) | — | the whole Model 1 stage is reproducible byte for byte |
| every integer, rank and string column | **0** | — | `start`, `register`, `max_run`, `dq_rank`, cores, accessions |
| `entropy`, `core_entropy` | **0** | 0.918 – 3.640 | pure Python arithmetic |
| Model 2 per-seed logits | **6.31e-03** | −4.42 – 82.15 | worst of all: `dq_logit_seed5` |
| Model 2 `dq_mean_logit` / `dq` | 5.10e-03 | −3.40 – 74.54 | averaging five seeds reduces it slightly |
| Model 2 `human_dq` | 2.85e-03 | −2.51 – 73.67 | |
| Model 3 per-seed scores | 4.81e-04 | −4.50 – 3.65 | worst: `A_groove_s20261008_DQ8` |
| Model 3 ensembles, `d_A_groove` | 3.16e-04 | −2.71 – 5.07 | |

**Worst deviation anywhere: 6.31e-03**, on a Model 2 seed logit.

### The tolerances, and why

| columns | atol | headroom over observed | fraction of the decision threshold |
|---|---|---|---|
| Model 2 logits (`dq`, `human_dq`, per-seed) | **0.05** | ~8x | 0.25% of the presentability gate of **20.0** |
| Model 3 scores (per-seed, ensemble, `d_A_groove`) | **0.01** | ~20x | 2.3% of the **0.4256** (500 nM) threshold |
| Model 1 scores (`pf`, `prefilter_score`) | **1e-6** | observed 0 | guards a wrong scikit-learn, allows BLAS reassociation |
| integers, ranks, positions | **0** | exact | a shift here is a real bug |
| strings and keys | exact | — | nothing stochastic produces them |

Two reasons for the headroom. First, only one CPU architecture and one GPU were
measured; other GPU generations, OpenBLAS instead of MKL, and ARM builds can
all deviate more. Second, and more important, **every tolerance stays far below
the threshold it protects.** A tolerance that could flip a published call would
be worthless: 0.05 is 400 times smaller than the gate of 20.0, so a run that
passes cannot have changed any peptide's presentability. That is the property
worth having, not a tight number.

A relative tolerance is offered as a fallback but is deliberately not the
primary criterion, because these are logits that cross zero.
`ens_A_groove_DQ2.5` is the worked example: its maximum *relative* deviation
between the two runs is **1.03**, which looks catastrophic, while the absolute
deviation is 1.1e-04 on a value passing through zero. Judging that column
relatively would fail a correct install.

## The files

| file | rows | produced by | compared with |
|---|---|---|---|
| `smoke_top_peptides.csv` | 800 | `mimiq.screen.tile_and_filter` | `smoke.json` |
| `full_windows.csv` | 101 | `mimiq.screen.cut` | `smoke.json` key/atol are suitable |
| `full_dq_scored.csv` | 101 | `mimiq.presentation.score` | `dq_scored.json` |
| `full_hits_with_human_dq.csv` | 30 | `mimiq.screen.human_score` | `full.json` |
| `full_allotype_scored.csv` | 30 | `mimiq.allotype.score` | `full.json` |

All five are the **CPU run**, because CPU is what CI has and what a reader
without a GPU can reproduce. The A100 run was then checked against them and
passes every column.

## Negative controls

The comparison is not vacuous. Three seeded faults were each caught, with the
offending column or key named, and each exited 1:

| seeded fault | what the comparison reported |
|---|---|
| one `dq` value shifted by 0.2 (4x the tolerance) | `column 'dq': max abs deviation 0.2 ... exceeds atol=0.05` |
| one peptide replaced | `key sets differ: 1 only in observed, 1 only in expected`, both named |
| one row deleted | `row count 29, expected 30` and the missing key named |

A missing observed file also exits 1 rather than passing silently.

## Reproducing the comparison yourself

```sh
examples/run_smoke.sh        # Model 1, no ESM-2, seconds
examples/run_full.sh         # all three models, needs MIMIQ_ESM2_DIR
```

Both end by running `tests/compare_output.py` against the matching file here.
To check an output you already have:

```sh
python tests/compare_output.py MY_OUTPUT.csv \
       tests/golden/full_allotype_scored.csv \
       --spec tests/golden/full.json
```
