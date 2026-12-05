"""MIMIQ command line
    mimiq --list                 show every stage and the module behind it
    mimiq <stage> [args...]      run that stage
    mimiq <stage> --help         that stage's own options
"""
import importlib
import sys

#: stage name -> (module, one-line description)
STAGES = {
    # EndoSnip -- antigen processing
    "train-processing":   ("mimiq.processing.train", "train the processing model (Model 1)"),
    "build-processing-dataset": ("mimiq.processing.build_dataset", "assemble Model 1's training table"),
    "eval-processing":    ("mimiq.processing.evaluate", "screening-recall evaluation of Model 1"),
    # PANQ -- HLA-DQ presentation
    "split":              ("mimiq.presentation.split", "write Model 2's train/val/test split"),
    "embed-residues":     ("mimiq.presentation.embed", "ESM-2 residue embeddings for Model 2"),
    "train-presentation": ("mimiq.presentation.train", "train the presentation model, all seeds"),
    "score-dq":           ("mimiq.presentation.score", "score peptides with Model 2 (mean logit)"),
    "pooling-ablation":   ("mimiq.presentation.model", "fit every pooling head; the ablation that chose cnn9"),
    #GROOVEQ -- allotype-resolved
    "assemble-allotype":  ("mimiq.allotype.assemble", "assemble Model 3's dataset"),
    "embed-allotype":     ("mimiq.allotype.embed", "ESM-2 embeddings for Model 3"),
    "train-allotype":     ("mimiq.allotype.train", "train the allotype model, all seeds"),
    "score-allotype":     ("mimiq.allotype.score", "score peptides with Model 3, both DQ arms"),
    "heldout-ensemble":   ("mimiq.allotype.heldout_ensemble", "mean-logit held-out ensemble over the three seeds"),
    "allotype-cutoffs":   ("mimiq.allotype.allotype_cutoffs", "the published per-arm cutoffs and the four-class call"),
    "paired-floors":      ("mimiq.allotype.paired_floors", "Figure 3D: paired AUC vs the composition and length floors"),
    # The screen
    "tile":               ("mimiq.screen.tile_and_filter", "stage 1: tile and apply Model 1"),
    "cut":                ("mimiq.screen.cut", "stage 2: keep the top-scoring windows"),
    "shard":              ("mimiq.screen.shard", "stage 3: deduplicate and shard"),
    "merge":              ("mimiq.screen.merge", "stage 5: merge shards, gate on mean logit"),
    "human-match":        ("mimiq.screen.human_match", "stage 6: exact 9-mer human matches"),
    "human-score":        ("mimiq.screen.human_score", "stage 7: score the human side"),
    "null":               ("mimiq.screen.null_and_pathways", "stage 8: null model and pathways"),
    "pathways-matched":   ("mimiq.screen.pathways_matched", "stage 8: pathway enrichment against a matched background"),
    "annotate":           ("mimiq.screen.annotate", "stage 9: UniProt annotation"),
    "tolerance-thymic":   ("mimiq.screen.tolerance_thymic", "thymic tolerance partition"),
    "tolerance-tissue":   ("mimiq.screen.tolerance_tissue", "tissue-specificity classes"),
    "cut-depth":          ("mimiq.screen.cut_depth", "cut-depth and GPU-cost sweep"),
    # Benchmark
    "bench-build":        ("mimiq.benchmark.build", "build the independent benchmark"),
    "bench-netmhciipan41": ("mimiq.benchmark.netmhciipan41", "score it with NetMHCIIpan-4.1"),
    "bench-netmhciipan43": ("mimiq.benchmark.netmhciipan43", "score it with NetMHCIIpan-4.3"),
    "bench-mixmhc2pred":  ("mimiq.benchmark.mixmhc2pred", "score it with MixMHC2pred"),
    "bench-compare":      ("mimiq.benchmark.compare_43", "the four-way per-study comparison"),
    "bench-api-version":  ("mimiq.benchmark.probe_api_version", "probe the IEDB API's NetMHCIIpan version"),
    "bench-cross-allele": ("mimiq.benchmark.cross_allele", "paired DQ2.5-vs-DQ8 discrimination for NetMHCIIpan-4.3"),
}


def _list():
    w = max(len(k) for k in STAGES)
    print("MIMIQ stages:\n")
    for name, (mod, desc) in STAGES.items():
        print(f"  {name:<{w}}  {desc}\n  {'':<{w}}  {mod}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print(f"Stages: {', '.join(STAGES)}")
        return 0
    if argv[0] in ("--list", "-l", "list"):
        return _list()
    stage = argv[0]
    if stage not in STAGES:
        print(f"mimiq: unknown stage {stage!r}. Try `mimiq --list`.", file=sys.stderr)
        return 2
    mod_name = STAGES[stage][0]
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "main"):
        print(f"mimiq: {mod_name} has no main(); run it with "
              f"`python -m {mod_name}`.", file=sys.stderr)
        return 2
    sys.argv = [mod_name.replace(".", "-")] + argv[1:]
    rc = mod.main()
    return 0 if rc is None else rc


if __name__ == "__main__":
    sys.exit(main())
