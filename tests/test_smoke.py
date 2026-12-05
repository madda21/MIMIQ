"""Tests that need neither ESM-2 nor a GPU.

The full demo is deliberately NOT a test: it needs 2.43 GB of ESM-2 weights.
tests/golden/full_allotype_scored.csv is compared by examples/run_full.sh,
which a user runs once they have fetched them.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_package_imports_without_side_effects():
    """Importing any module must not run a job or read sys.argv."""
    import importlib
    for mod in ("mimiq", "mimiq.cli", "mimiq.esm2", "mimiq.losses", "mimiq.paths",
                "mimiq.processing.train", "mimiq.presentation.model",
                "mimiq.allotype.model", "mimiq.allotype.score",
                "mimiq.screen.merge", "mimiq.screen.shard", "mimiq.screen.cut_depth"):
        importlib.import_module(mod)


def test_every_cli_stage_resolves():
    """Every advertised stage must exist and expose main()."""
    import importlib
    from mimiq import cli
    for name, (mod_name, _desc) in cli.STAGES.items():
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "main"), f"{name} -> {mod_name} has no main()"


def test_esm2_revision_is_pinned():
    from mimiq import esm2
    assert esm2.REVISION == "08e4846e537177426273712802403f7ba8261b6c"
    assert esm2.TOTAL_BYTES == 2609507429
    assert set(esm2.FILES) == {
        "model.safetensors", "config.json", "vocab.txt",
        "tokenizer_config.json", "special_tokens_map.json"}


def test_no_unpinned_esm_load_sites():
    """No module may call from_pretrained outside mimiq/esm2.py."""
    import pathlib
    offenders = []
    for p in pathlib.Path(ROOT, "mimiq").rglob("*.py"):
        if p.name == "esm2.py":
            continue
        if "from_pretrained" in p.read_text():
            offenders.append(str(p.relative_to(ROOT)))
    assert not offenders, f"unpinned ESM-2 load sites: {offenders}"


def test_processing_model_loads_and_has_1397_features():
    import pickle
    p = os.path.join(ROOT, "models", "processing", "prefilter_v3_model.pkl")
    with open(p, "rb") as fh:
        m = pickle.load(fh)
    assert m["n_features"] == 1397
    assert m["clf"].n_features_in_ == 1397
    assert m["flank"] == 6 and m["rich"] is True


def test_split_definitions_have_expected_membership():
    """The three split files are the reproducibility anchor; guard their counts.

    The split definitions are bulk data and ship in the external archive, not in
    the repository, so this test skips unless that archive has been extracted.
    Point MIMIQ_SPLITS at the extracted directory, or place it at data/splits.
    """
    import pandas as pd
    from mimiq.paths import SPLITS as d
    if not os.path.isdir(d):
        pytest.skip(
            f"split definitions not present at {d}: they are in the external "
            f"data archive, which is not part of this repository. Extract it and "
            f"set MIMIQ_SPLITS to run this test.")

    m1 = pd.read_csv(os.path.join(d, "m1_prefilter_dataset.csv"))
    assert len(m1) == 414_067
    assert m1.peptide.nunique() == 414_067
    assert (m1.locus.isin(("DR", "DP"))).sum() == 264_982

    m2 = pd.read_csv(os.path.join(d, "m2_dataset_split.csv"))
    assert len(m2) == 228_624
    tr = m2[m2.split == "train"]
    assert (tr.label == 1).sum() == 30_494
    assert (tr.label == 0).sum() == 130_383

    m3 = pd.read_csv(os.path.join(d, "m3_dataset_A_groove.csv.gz"))
    assert len(m3) == 39_431
    assert m3.peptide.nunique() == 28_513
    assert dict(m3.source.value_counts()) == {
        "generated": 17_595, "observed": 11_730, "other_allotype": 10_106}


def test_groove_reference_tables_are_consistent():
    """groove_keys.txt indexes groove_esm2_mean.npy; the lengths must agree."""
    import numpy as np
    from mimiq.paths import REFERENCE as d
    keys = [l.strip() for l in open(os.path.join(d, "groove_keys.txt")) if l.strip()]
    G = np.load(os.path.join(d, "groove_esm2_mean.npy"))
    assert len(keys) == G.shape[0], (len(keys), G.shape)
    assert all(len(k) == 34 for k in keys), "every groove key is a 34-mer"
    assert G.shape[1] == 1280


def test_allotype_checkpoints_agree_on_the_groove_index():
    """All three seeds must resolve DQ2.5 and DQ8 to the same groove rows."""
    import torch
    from mimiq.allotype import score as S
    d = os.path.join(ROOT, "models", "allotype")
    seen = None
    for seed in S.SEEDS:
        # weights_only=False: the repo's own shipped checkpoint, not untrusted
        # input. torch 2.6 flipped this default to True.
        ck = torch.load(os.path.join(d, f"A_groove_s{seed}.pt"),
                        map_location="cpu", weights_only=False)
        assert ck["groove_enc"] == "esm2mean"
        assert ck["fuse"] == "pre_pool"
        assert int(ck["seed"]) == seed
        g_of = {k: i for i, k in enumerate(ck["gkeys"])}
        this = {a: g_of[S.PSEUDO[a]] for a in S.ARMS}
        if seen is None:
            seen = this
        assert this == seen, f"seed {seed} disagrees: {this} vs {seen}"


def test_smoke_demo_matches_the_golden_file():
    golden = os.path.join(ROOT, "tests", "golden", "smoke_top_peptides.csv")
    if not os.path.exists(golden):
        pytest.skip("golden file absent")
    out = os.path.join(ROOT, "tests", "out", "smoke")
    os.makedirs(out, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "mimiq.screen.tile_and_filter",
         os.path.join(ROOT, "examples", "demo_bacterial.faa"),
         os.path.join(ROOT, "models", "processing", "prefilter_v3_model.pkl"),
         out, "--step", "3", "--workers", "1"],
        cwd=ROOT, check=True)
    rc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tests", "compare_output.py"),
         os.path.join(out, "top_peptides.csv"), golden,
         "--spec", os.path.join(ROOT, "tests", "golden", "smoke.json")],
        cwd=ROOT).returncode
    assert rc == 0
