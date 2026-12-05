#!/usr/bin/env python3
"""reports which NetMHCIIpan version an unversioned IEDB method currently serves and writes netmhc43_out/api_version_probe.csv."""
import json, sys, time, urllib.parse, urllib.request
import pandas as pd

API = "https://tools-cluster-interface.iedb.org/tools_api/mhcii/"
UA = "Mozilla/5.0 (academic benchmark)"
CACHE = "indep_out/netmhciipan_indep_cache.json"
KEY = "HLA-DQA1*05:05/DQB1*03:01|15|0"
ALLELE = "HLA-DQA1*05:05/DQB1*03:01"
METHODS = ["netmhciipan_el", "netmhciipan_el-4.0", "netmhciipan_el-4.1",
           "netmhciipan_el-4.2", "netmhciipan_el-4.3"]


def q(method, peps):
    fasta = "".join(f">p{i}\n{p}\n" for i, p in enumerate(peps))
    data = urllib.parse.urlencode({"method": method, "sequence_text": fasta,
                                   "allele": ALLELE, "length": "15"}).encode()
    req = urllib.request.Request(API, data=data, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode("utf-8", "replace")


def parse(t):
    lines = t.strip().split("\n")
    hdr = lines[0].split("\t")
    ip, ir = hdr.index("peptide"), hdr.index("rank")
    out = {}
    for ln in lines[1:]:
        f = ln.split("\t")
        if len(f) <= max(ip, ir):
            continue
        try:
            rk = float(f[ir])
        except ValueError:
            continue
        if f[ip] not in out or rk < out[f[ip]]:
            out[f[ip]] = rk
    return out


def main():
    d = json.load(open(CACHE))[KEY]
    peps = list(d)[:20]
    cached = {p: d[p][0] for p in peps}
    rows = []
    for m in METHODS:
        got = parse(q(m, peps))
        match = sum(1 for p in peps if got.get(p) == cached[p])
        rows.append({"method": m, "n_probe": len(peps),
                     "exact_rank_matches_to_original_cache": f"{match}/{len(peps)}",
                     "identical": match == len(peps)})
        print(f"{m:22s} {match}/{len(peps)}", flush=True)
        time.sleep(2)
    R = pd.DataFrame(rows)
    R.to_csv("netmhc43_out/api_version_probe.csv", index=False)
    print("\n" + R.to_string(index=False))
    hit = R[R.identical]
    print("\nVERDICT: the unversioned `netmhciipan_el` endpoint used by the original "
          f"benchmark is {list(hit.method) if len(hit) else 'UNRESOLVED'}")


if __name__ == "__main__":
    main()
