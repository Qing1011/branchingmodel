#!/usr/bin/env python3
"""
fast_sim.py — vectorized, statistically-identical reimplementation of
codes/arxiv/branching_v_tx.py::superspreading_T_Loc_varrying (static-W synthetic DGP).

Same generative process:
  - offspring per infector ~ NB(n=r, p=Ptx[t, loc]); real = round(offspring * susceptible_frac)
  - timing = ceil( Gamma(Z,Zb) + U*Gamma(D,Db) + t )
  - destination ~ categorical over column W[:,origin]  (column-stochastic)
  - susceptible depletion at origin via TotInf/pop
Only change: the per-event destination draw is grouped by origin and sampled from the
sparse support of W[:,origin] (W has ~5 nonzeros/column) -> ~100x faster, same law.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import numpy as np
import scipy.stats as SSA


def precompute_dest(W):
    """Per-origin sparse destination support (idx, prob) from column-stochastic W."""
    N = W.shape[0]
    dest_idx, dest_p = [], []
    for j in range(N):
        col = W[:, j]
        nz = np.nonzero(col)[0]
        if nz.size == 0:
            dest_idx.append(np.array([j])); dest_p.append(np.array([1.0]))
        else:
            p = col[nz].astype(np.float64); p = p / p.sum()
            dest_idx.append(nz); dest_p.append(p)
    return dest_idx, dest_p


def simulate(T, num_fips, locs, sizes, r, Ptx, pop, paras, dest_idx, dest_p, es_idx):
    """
    Returns NewInf (num_fips, T). Ptx: (T, num_fips) daily NB p; paras=(Z,Zb,D,Db).
    RNG: single default_rng(es_idx) drives everything (NB, gamma, destinations).
    """
    Z, Zb, D, Db = paras
    rng = np.random.default_rng(es_idx)
    NewInf = np.zeros((num_fips, T), dtype=np.int64)
    TotInf = np.zeros((num_fips, T), dtype=np.int64)
    for loc, s in zip(locs, sizes):
        NewInf[loc, 0] = s
    TotInf[:, 0] = NewInf[:, 0]

    for ti in range(T):
        infectors = NewInf[:, ti]
        active = np.nonzero(infectors > 0)[0]
        if active.size:
            immu = np.clip(1.0 - TotInf[:, ti] / pop, 0.0, None)
            origins = []
            for loc in active:
                n = int(infectors[loc])
                sam = rng.negative_binomial(r, Ptx[ti, loc], size=n)
                real = np.round(sam * immu[loc]).astype(np.int64)
                tot = int(real.sum())
                if tot > 0:
                    origins.append(np.full(tot, loc, dtype=np.int64))
            if origins:
                oc = np.concatenate(origins)
                z = oc.size
                latency = SSA.gamma.rvs(a=Z, scale=Zb, size=z, random_state=rng)
                infectious = SSA.gamma.rvs(a=D, scale=Db, size=z, random_state=rng)
                times = np.ceil(latency + rng.random(z) * infectious + ti).astype(np.int64)
                valid = times <= (T - 1)
                oc, tv = oc[valid], times[valid]
                # group by origin -> batched destination draw from sparse support
                order = np.argsort(oc, kind="stable")
                oc_s, tv_s = oc[order], tv[order]
                uni, starts = np.unique(oc_s, return_index=True)
                bounds = np.append(starts, oc_s.size)
                for k, o in enumerate(uni):
                    a, b = bounds[k], bounds[k + 1]
                    c = b - a
                    d = rng.choice(dest_idx[o], size=c, p=dest_p[o])
                    np.add.at(NewInf, (d, tv_s[a:b]), 1)
        TotInf[:] = np.cumsum(NewInf, axis=1)
    return NewInf
