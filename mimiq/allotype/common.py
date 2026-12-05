#!/usr/bin/env python3
"""Shared constants and helpers for the allotype stages.

components() builds connected components over shared k-mers, which is what the
split groups on. Passing also_group additionally merges by protein, without which
proteins straddle the split.

Accessions are normalised before grouping: UNIPROT:P15502 and P15502 must land in
one component.
"""
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.environ.get("MIMIQ_ALLOTYPE_ROOT", "")
V8 = f"{ROOT}/analysis/allotype_v8"
DATA = f"{V8}/data"
MODELS = f"{V8}/models"
RESULTS = f"{V8}/results"
SENT = f"{V8}/sentinels"

# --- fixed biology / reference constants, each with its provenance -------------------
# pseudosequences read from refdata/netmhciipan43/NetMHCIIpan_train/pseudosequence.2023.dat
DQ25_ALLELE = "HLA-DQA10501-DQB10201"       # DQA1*05:01/DQB1*02:01
DQ8_ALLELE = "HLA-DQA10301-DQB10302"        # DQA1*03:01/DQB1*03:02
# 500 nM on the NetMHCIIpan 1-log50k(aff) scale: 1 - log(500)/log(50000)
T500 = 0.4256251898
AA20 = "ACDEFGHIKLMNPQRSTVWY"
VALID = set(AA20)
MINLEN, MAXLEN = 13, 25      # the unlabelled draw range, and the peptide cap
CORE = 9                     # 9-mer binding core: the unit the split groups on
EMB_MAXLEN, EMB_DIM = 25, 1280

_t0 = time.time()


def log(m):
    print(f"[{time.time() - _t0:8.1f}s] {m}", flush=True)


def md5file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def md5str(s):
    return hashlib.md5(s.encode()).hexdigest()


def split_bucket(key, nbuckets=10):
    """Deterministic, PYTHONHASHSEED-independent bucket for a group key."""
    return int(hashlib.md5(("v8salt\x00" + str(key)).encode()).hexdigest()[:8], 16) % nbuckets


# --- peptide normalisation ------------------------------------------------------------
# THE RULE, stated once and applied to every side of every comparison.
#   1. delete bracketed mass annotations          \[[0-9]+(\.[0-9]+)?\]
#   2. delete parenthesised annotations           \([^)]*\)
#   3. delete every character that is not a letter
#   4. uppercase
#   5. a residue outside ACDEFGHIKLMNPQRSTVWY makes the peptide NON-CANONICAL; such
#      peptides are DROPPED and COUNTED, never silently kept or silently lost.
# Steps 1-4 are the SysteMHC survey's rule widened by its own
# reference-side extension. No I/L collapse. No deduplication inside the normaliser.
_BRACKET = re.compile(r"\[[0-9]+(?:\.[0-9]+)?\]")
_PAREN = re.compile(r"\([^)]*\)")
_NONALPHA = re.compile(r"[^A-Za-z]")


def normalise(pep):
    s = _BRACKET.sub("", str(pep))
    s = _PAREN.sub("", s)
    s = _NONALPHA.sub("", s)
    return s.upper()


def is_canonical(pep):
    return bool(pep) and set(pep) <= VALID


# --- fasta ---------------------------------------------------------------------------
_ACC_IN_HEADER = re.compile(r"^(?:sp|tr)\|([A-Z0-9]+)\|")


def read_fasta(path):
    """Yield (accession, sequence). Accession is the UniProt accession when the header
    is in `sp|ACC|NAME` form, otherwise the first whitespace-delimited token."""
    acc, buf = None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    yield acc, "".join(buf)
                head = line[1:].strip()
                m = _ACC_IN_HEADER.match(head)
                acc = (m.group(1) if m else head.split()[0]).upper()
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        yield acc, "".join(buf)


def norm_acc(a):
    """Normalised UniProt accession: strip db prefixes, isoform and version suffixes.
    Accessions must be normalised before grouping, or UNIPROT:P15502 and P15502
    were different proteins."""
    a = re.sub(r"^(UNIPROT|UniProt|uniprot|sp|tr|SP|TR)[:|]", "", str(a).strip())
    a = a.split("|")[0]
    return re.sub(r"-\d+$", "", re.sub(r"\.\d+$", "", a)).upper()


# --- stage sentinels -----------------------------------------------------------------
def write_stage(stage, artefacts, extra=None):
    """Write <stage>.done AFTER every artefact exists. Re-hashes from disk."""
    os.makedirs(SENT, exist_ok=True)
    rec = {"stage": stage,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID", "NOT_IN_SLURM"),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "artefacts": {}}
    missing = [p for p in artefacts if not os.path.exists(p)]
    if missing:
        sys.exit(f"FATAL {stage}: declared artefacts missing: {missing}")
    for p in artefacts:
        rec["artefacts"][os.path.relpath(p, V8)] = {"md5": md5file(p),
                                                    "bytes": os.path.getsize(p)}
    if extra:
        rec["extra"] = extra
    with open(f"{SENT}/{stage}.done", "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    log(f"sentinel {SENT}/{stage}.done written with {len(artefacts)} artefacts")
    return rec


def require_stage(stage):
    """Re-verify a previous stage's artefacts against its recorded md5s."""
    p = f"{SENT}/{stage}.done"
    if not os.path.exists(p):
        sys.exit(f"FATAL: upstream stage {stage} has no sentinel at {p}")
    rec = json.load(open(p))
    bad = []
    for rel, meta in rec["artefacts"].items():
        full = f"{V8}/{rel}"
        if not os.path.exists(full):
            bad.append(f"{rel}: MISSING")
        else:
            got = md5file(full)
            if got != meta["md5"]:
                bad.append(f"{rel}: md5 {got} != recorded {meta['md5']}")
    if bad:
        sys.exit(f"FATAL: upstream stage {stage} artefacts changed or vanished:\n  "
                 + "\n  ".join(bad))
    log(f"upstream {stage} verified: {len(rec['artefacts'])} artefacts, md5s match "
        f"(job {rec['slurm_job_id']})")
    return rec


def components(peptides, k=CORE, also_group=None):
    """Connected components over shared k-mers. `also_group` optionally
    supplies a second relation to union on (e.g. a protein accession per peptide), which
    matters: k-mer components alone let PROTEINS straddle the split.

    Returns {peptide: component_id}.
    """
    peps = list(peptides)
    idx = {p: i for i, p in enumerate(peps)}
    parent = list(range(len(peps)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    seen = {}
    for p in peps:
        i = idx[p]
        for j in range(max(1, len(p) - k + 1)):
            c = p[j:j + k]
            if c in seen:
                union(seen[c], i)
            else:
                seen[c] = i
    if also_group is not None:
        first = {}
        for p in peps:
            g = also_group.get(p)
            if g is None or g == "" or g != g:
                continue
            i = idx[p]
            if g in first:
                union(first[g], i)
            else:
                first[g] = i
    return {p: find(idx[p]) for p in peps}
