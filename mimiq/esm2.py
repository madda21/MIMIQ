"""Where MIMIQ loads ESM-2, with the revision pinned.
"""
import hashlib
import os

REPO_ID = "facebook/esm2_t33_650M_UR50D"
REVISION = "08e4846e537177426273712802403f7ba8261b6c"

#: Embedding width and the residue-window length the models were trained on.
EMB_DIM = 1280
EMB_MAXLEN = 25

#: Default location of the verified local snapshot, overridable by env var.
ENV_DIR = "MIMIQ_ESM2_DIR"

#: The five files a usable snapshot must contain, with their digests.
FILES = {
    "model.safetensors": (
        2609506392,
        "9595441349dfbef0f579bd2710f86df3",
        "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
    ),
    "config.json": (
        724,
        "82be7970357471ebab01ade58d113801",
        "539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b",
    ),
    "vocab.txt": (
        93,
        "9163f5c7cfb0f97197d192d34ebb9740",
        "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
    ),
    "tokenizer_config.json": (
        95,
        "583bf2582e8040d1771b085d5fcaa097",
        "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    ),
    "special_tokens_map.json": (
        125,
        "85cb512e2bba471ec4ff32e06610cceb",
        "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    ),
}

#: Total download size, for scripts/download_esm2.sh to print before starting.
TOTAL_BYTES = sum(v[0] for v in FILES.values())


def _digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(local_dir=None):
    """Resolve the snapshot directory, or return None if none is configured."""
    d = local_dir or os.environ.get(ENV_DIR)
    return os.path.abspath(d) if d else None


def verify(local_dir=None, algo="md5"):
    """Check every file in the snapshot. Returns the directory it verified.
    """
    d = snapshot_dir(local_dir)
    if d is None:
        raise FileNotFoundError(
            f"No ESM-2 snapshot configured. Set ${ENV_DIR} or pass local_dir=. "
            f"Run scripts/download_esm2.sh to create one."
        )
    idx = {"md5": 1, "sha256": 2}[algo]
    bad = []
    for name, spec in FILES.items():
        p = os.path.join(d, name)
        if not os.path.exists(p):
            bad.append(f"{name}: missing")
            continue
        size = os.path.getsize(p)
        if size != spec[0]:
            bad.append(f"{name}: {size} bytes, expected {spec[0]}")
            continue
        got = _digest(p, algo)
        if got != spec[idx]:
            bad.append(f"{name}: {algo} {got}, expected {spec[idx]}")
    if bad:
        raise ValueError(
            f"ESM-2 snapshot at {d} does not match revision {REVISION}:\n  "
            + "\n  ".join(bad)
        )
    return d


def load(device="cpu", local_dir=None, verify_digests=True, algo="md5"):
    """Return (tokenizer, model) for the pinned revision, in eval mode.
    """
    from transformers import AutoModel, AutoTokenizer

    d = snapshot_dir(local_dir)
    if d is not None:
        if verify_digests:
            verify(d, algo=algo)
        src, kwargs = d, {}
    else:
        src, kwargs = REPO_ID, {"revision": REVISION}
    tok = AutoTokenizer.from_pretrained(src, **kwargs)
    esm = AutoModel.from_pretrained(src, **kwargs).to(device).eval()
    for p in esm.parameters():          # frozen in every MIMIQ model
        p.requires_grad_(False)
    return tok, esm


def provenance():
    """One-line source description, for writing into output headers and logs."""
    d = snapshot_dir()
    where = d if d else f"hub:{REPO_ID}"
    return f"esm2={REPO_ID}@{REVISION} from={where}"
