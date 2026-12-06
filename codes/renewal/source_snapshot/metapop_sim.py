#!/usr/bin/env python3
"""
metapop_sim.py
==============
Metapopulation (3142 US counties) branching simulator with mobility, two offspring modes:

  mode="theirmodel"  : offspring on each GI-day s ~ INDEPENDENT NB(inc*w_s*r, p)   (renewal/NB-consistent)
  mode="branching"   : total brood per cohort ~ NB(inc*r, p), multinomially spread over the GI
                       (standard Lloyd-Smith person-level superspreading, = your original simulator)

Shared: fixed R = 2.5 (per request), p = r/(R+r); seeds NY/SantaClara/Suffolk/King (50,50,20,20);
susceptible depletion at the origin (matches branching_sim_real_p2); each offspring's destination
county drawn from the mobility column W[:,origin]. Returns NewInf (N, T).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, numpy as np
from scipy.stats import gamma

P = str(PACKAGE_ROOT)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
SEEDS_LOC = [1858, 228, 1229, 2969]; SEEDS_N = [50, 50, 20, 20]
R_FIXED = 2.5

def gi_discrete(mean=6.0, sd=2.6, K=40):
    a = (mean/sd)**2; rate = a/mean
    w = np.array([gamma.cdf(s+0.5, a, scale=1/rate) - gamma.cdf(s-0.5, a, scale=1/rate)
                  for s in range(1, K+1)])
    return w/w.sum()
W_GI = gi_discrete()

def load_inputs():
    """Load mobility (cache to .npy) + population; build sparse destination lists per origin.
    Cluster-portable: reads from data/ (or env W_AVG_NPY / POP_CSV) first; falls back to the
    original repo CSVs only if present. For the cluster, copy data/W_avg.npy + data/pop_new.csv."""
    npy = os.environ.get("W_AVG_NPY", os.path.join(DATA, "W_avg.npy"))
    if os.path.exists(npy):
        W = np.load(npy)
    else:
        # No cached .npy: parse the CSV (data/W_avg.csv, env W_AVG_CSV, or the repo copy),
        # then cache the .npy so subsequent jobs are fast.
        csv = os.environ.get("W_AVG_CSV", os.path.join(DATA, "W_avg.csv"))
        if not os.path.exists(csv):
            csv = P + "/codes/W_avg.csv"
        print(f"[metapop_sim] W_avg.npy not found; parsing {csv} (one-time, slow) ...", flush=True)
        W = np.loadtxt(csv).astype(np.float32)
        np.save(os.path.join(DATA, "W_avg.npy"), W)     # cache for subsequent jobs
    pop_csv = os.environ.get("POP_CSV", os.path.join(DATA, "pop_new.csv"))
    if not os.path.exists(pop_csv):
        pop_csv = P + "/codes/pop_new.csv"
    pop = np.loadtxt(pop_csv).astype(np.float64)
    N = len(pop)
    # column i = destination distribution from origin i; normalise defensively
    dest_idx, dest_p = [], []
    for i in range(N):
        col = W[:, i]; nz = np.nonzero(col)[0]
        if len(nz) == 0:
            dest_idx.append(np.array([i])); dest_p.append(np.array([1.0]))
        else:
            p = col[nz].astype(np.float64); p /= p.sum()
            dest_idx.append(nz); dest_p.append(p)
    return W, pop, dest_idx, dest_p

def simulate(r, mode, dest_idx, dest_p, pop, R=R_FIXED, T=60, es_idx=0, w=W_GI):
    N = len(pop); K = len(w)
    p = r/(R + r)
    rng = np.random.default_rng(es_idx)
    NewInf = np.zeros((N, T), dtype=np.int64)
    TotInf = np.zeros((N, T), dtype=np.int64)
    for loc, n0 in zip(SEEDS_LOC, SEEDS_N):
        NewInf[loc, 0] = n0; TotInf[loc, 0] = n0
    for t in range(T):
        active = np.nonzero(NewInf[:, t] > 0)[0]
        if active.size:
            immu = np.clip(1.0 - TotInf[:, t] / pop, 0.0, 1.0)
            for i in active:
                ni = NewInf[i, t]
                if mode == "theirmodel":
                    counts = rng.negative_binomial(ni * w * r, p)          # per offset s (len K)
                else:  # branching
                    brood = rng.negative_binomial(ni * r, p)               # total brood
                    counts = rng.multinomial(brood, w) if brood > 0 else np.zeros(K, np.int64)
                counts = np.floor(counts * immu[i]).astype(np.int64)        # susceptible depletion (origin)
                di, dp = dest_idx[i], dest_p[i]
                for s in range(K):
                    c = counts[s]; tt = t + s + 1
                    if c > 0 and tt < T:
                        arr = rng.multinomial(c, dp)
                        np.add.at(NewInf[:, tt], di, arr)
        TotInf[:, t] = (TotInf[:, t-1] if t > 0 else 0) + NewInf[:, t]
    return NewInf

if __name__ == "__main__":
    import time
    W, pop, di, dp = load_inputs(); print("inputs loaded; N =", len(pop))
    for mode in ["theirmodel", "branching"]:
        t0 = time.time(); A = simulate(0.3, mode, di, dp, pop, es_idx=1)
        print(f"[{mode}] r=0.3: shape {A.shape}, total {A.sum():,}, counties touched "
              f"{(A.sum(1) > 0).sum()}, {time.time()-t0:.1f}s")
