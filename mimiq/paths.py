"""provides the shipped reference, model and results paths, resolved relative to the installed package and each overridable by an environment variable."""
import os

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.environ.get("MIMIQ_ROOT") or os.path.dirname(PKG_ROOT)


def _d(env, *parts):
    return os.environ.get(env) or os.path.join(REPO_ROOT, *parts)


DATA = _d("MIMIQ_DATA", "data")
SPLITS = _d("MIMIQ_SPLITS", "data", "splits")
REFERENCE = _d("MIMIQ_REFERENCE", "reference")
TRAINING = _d("MIMIQ_TRAINING", "data", "training")
MODELS = _d("MIMIQ_MODELS", "models")
RESULTS = _d("MIMIQ_RESULTS", "results")
EXAMPLES = _d("MIMIQ_EXAMPLES", "examples")
PROVENANCE = _d("MIMIQ_PROVENANCE", "provenance")

MODELS_PROCESSING = os.path.join(MODELS, "processing")
MODELS_PRESENTATION = os.path.join(MODELS, "presentation")
MODELS_ALLOTYPE = os.path.join(MODELS, "allotype")


def need(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found at {path}")
    return path
NOT_PORTABLE = 69


def require_published_workspace(stage, path, what):
    import sys

    if path and os.path.exists(path):
        return path
    if os.environ.get("MIMIQ_ALLOTYPE_ROOT"):
        missing = (f"It needs {path}, which is not present. That path exists only in\n"
                   f"the environment the paper's runs were done in, so this stage does\n"
                   f"not run anywhere else.")
    else:
        missing = ("It needs the workspace the paper's runs were done in, named by the\n"
                   "MIMIQ_ALLOTYPE_ROOT environment variable, which is unset. That\n"
                   "workspace exists only on the authors' machine, so this stage does\n"
                   "not run anywhere else.")
    print(
        f"{stage} {what}.\n"
        f"\n"
        f"{missing}\n"
        f"What it produced is already in this repository: the weights under\n"
        f"models/ and the reference tables under reference/.\n"
        f"\n"
        f"The runnable path is the screening pipeline, which needs nothing outside\n"
        f"this repository: mimiq tile, cut, score-dq, human-match, human-score,\n"
        f"then score-allotype to apply these weights. examples/run_full.sh runs\n"
        f"all of it on the bundled demo. See the README.",
        file=sys.stderr)
    sys.exit(NOT_PORTABLE)
