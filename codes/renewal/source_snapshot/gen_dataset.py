#!/usr/bin/env python3
"""
gen_dataset.py <train|test> — generate metapop outbreaks (their-model / per-GI-day NB DGP).

  train : N_TRAIN outbreaks, r ~ log-uniform[0.025, 20] (1 realisation each; default 6300) -> data/train_B/
  test  : 8 fixed test r-values x G_MAX realisations      (default G_MAX=50 -> 400)          -> data/test_B/

Each outbreak -> data/<set>/NewInf_<idx>.npy.gz (N x T int32); labels in labels.csv (idx, r).
SLURM array support: set SHARD / NSHARDS to split the (r, realisation) task list across
array tasks; each writes labels_part_<shard>.csv, then run `python gen_dataset.py <set> --combine`.
Single-process (no SHARD) writes labels.csv directly. DGP fixed R=2.5; MODE env overrides mode.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, gzip, csv, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metapop_sim as M

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
MODE = os.environ.get("MODE", "theirmodel")           # DGP: theirmodel (per-GI-day NB) | branching
G_MAX = int(os.environ.get("G_MAX", "0"))             # 0 -> use per-set default (test only)
ES0   = int(os.environ.get("ES0", "1000"))            # base RNG seed offset (reproducible)

# train: continuous log-uniform r (1 realisation each); test: 8 fixed r-values, replicated.
N_TRAIN     = int(os.environ.get("N_TRAIN", "6300"))
R_LO, R_HI  = 0.025, 20.0
R_SEED      = int(os.environ.get("R_SEED", "7"))      # fixed -> all shards agree on the r list
R_TEST      = [0.025, 0.06, 0.1, 0.286, 0.3, 0.6, 1.0, 2.0]

def train_r_values():
    rng = np.random.default_rng(R_SEED)
    return np.exp(rng.uniform(np.log(R_LO), np.log(R_HI), N_TRAIN))

def save_gz(path, arr):
    with gzip.open(path, "wb") as f:
        np.save(f, arr.astype(np.int32))

def touched(A):                                        # require a non-trivial outbreak
    return (A.sum(1) > 0).sum() >= 5

def task_list(r_values, g_max):
    """Deterministic global task list: (idx, r, es_seed). idx is stable across shards."""
    tasks, idx = [], 0
    for si, r in enumerate(r_values):
        for g in range(g_max):
            tasks.append((idx, float(r), ES0 + si * 100000 + g)); idx += 1
    return tasks

def combine(name):
    d = os.path.join(DATA, name)
    rows = []
    for pf in sorted(glob.glob(os.path.join(d, "labels_part_*.csv"))):
        rows += list(csv.reader(open(pf)))
    rows = [r for r in rows if r and r[0] != "idx"]
    rows.sort(key=lambda r: int(r[0]))
    with open(os.path.join(d, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "r"]); w.writerows(rows)
    print(f"[combine] {name}: wrote labels.csv with {len(rows)} rows")

def main():
    which = sys.argv[1]
    name  = {"train": "train_B", "test": "test_B"}[which]
    if len(sys.argv) > 2 and sys.argv[2] == "--combine":
        combine(name); return
    if which == "train":
        r_values, g_max = train_r_values(), 1       # continuous log-uniform r, 1 realisation each
    else:
        r_values, g_max = R_TEST, (G_MAX or 50)
    d = os.path.join(DATA, name); os.makedirs(d, exist_ok=True)

    W, pop, di, dp = M.load_inputs(); print(f"[{name}] inputs loaded N={len(pop)} mode={MODE}", flush=True)
    tasks = task_list(r_values, g_max)
    shard = int(os.environ.get("SHARD", "-1")); nsh = int(os.environ.get("NSHARDS", "1"))
    mine = tasks if shard < 0 else tasks[shard::nsh]
    print(f"[{name}] total {len(tasks)} outbreaks; this shard {len(mine)} "
          f"(SHARD={shard}/{nsh})", flush=True)

    rows = []
    import time; t0 = time.time()
    for j, (idx, r, es) in enumerate(mine):
        A = M.simulate(r, MODE, di, dp, pop, es_idx=es)
        while not touched(A):                          # resample dud seeds
            es += 777; A = M.simulate(r, MODE, di, dp, pop, es_idx=es)
        save_gz(os.path.join(d, f"NewInf_{idx}.npy.gz"), A)
        rows.append([idx, r])
        if (j + 1) % 50 == 0:
            print(f"[{name}] {j+1}/{len(mine)}  ({time.time()-t0:.0f}s)", flush=True)

    if shard < 0:
        with open(os.path.join(d, "labels.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["idx", "r"]); w.writerows(rows)
        print(f"[{name}] done: {len(rows)} outbreaks -> labels.csv  ({time.time()-t0:.0f}s)", flush=True)
    else:
        with open(os.path.join(d, f"labels_part_{shard}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerows(rows)
        print(f"[{name}] shard {shard} done: {len(rows)} outbreaks -> labels_part_{shard}.csv", flush=True)

if __name__ == "__main__":
    main()
