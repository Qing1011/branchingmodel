#!/usr/bin/env python3
"""
renewal_shard.py — renewal/NB (their default joint R,k) on a SHARD of the test set, for SLURM arrays.
Each array task fits its slice of outbreaks at 3 aggregation levels and writes one part file:
  results/renewal_parts/part_<SHARD>.csv   rows: idx, true_r, <nat med,lo,hi>, <cities...>, <alloc...>
Merge with merge_compare.py after the array finishes.
Env: SHARD, NSHARDS, TEST_SET (default test_B). CPU only (numpy/scipy); no GPU, no graph edges needed.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, gzip, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from renewal_nb import gi_from_simulator, fit_renewal_nb, aggregate

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data"); RES = os.path.join(HERE, "results")
TEST_SET = os.environ.get("TEST_SET", "test_B")
LEVELS = ["national", "outbreak-cities"]     # all-locations dropped (over-pooled, uninformative)
SHARD = int(os.environ.get("SHARD", "0")); NSH = int(os.environ.get("NSHARDS", "1"))

def load_gz(path):
    with gzip.open(path, "rb") as f:
        return np.load(f)

def main():
    import time; t0 = time.time()
    d = os.path.join(DATA, TEST_SET)
    rows = list(relocated_dict_reader(open(os.path.join(d, "labels.csv"))))
    mine = rows[SHARD::NSH]                                   # deterministic interleaved slice
    w = gi_from_simulator()
    outdir = os.path.join(RES, "renewal_parts"); os.makedirs(outdir, exist_ok=True)
    out = []
    for j, row in enumerate(mine):
        idx, r = row["idx"], float(row["r"])
        A = load_gz(os.path.join(d, f"NewInf_{idx}.npy.gz")).astype(float)
        vals = []
        for lv in LEVELS:
            dd = fit_renewal_nb(aggregate(A, lv), w)          # R free (joint) -> does not know R
            vals += [dd["k_med"], dd["k_lo"], dd["k_hi"]]
        out.append([idx, r] + vals)
        if (j + 1) % 5 == 0:
            print(f"[shard {SHARD}/{NSH}] {j+1}/{len(mine)} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(outdir, f"part_{SHARD}.csv"), "w", newline="") as f:
        csv.writer(f).writerows(out)
    print(f"[shard {SHARD}/{NSH}] done: {len(out)} outbreaks -> renewal_parts/part_{SHARD}.csv "
          f"({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
