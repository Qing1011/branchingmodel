#!/usr/bin/env python3
"""
sa_run.py — Item-1 sensitivity driver on the FINALISED clean-build model (new).

Three mis-specification axes (R1's ask: seeding AND migration), one perturbed per run:
  size       (P3) — overall seeding size   kappa ~ LogNormal(mean 1, sigma)
  split      (P4) — relative seeding split, total held fixed
  migrate    (P1) — overall migration rate lambda ~ LogNormal(mean 1, sigma)
  migstruct  (P2) — element-wise migration structure (per-edge log-normal), rate ~ fixed
plus 'baseline' (sigma=0, seeds + W unperturbed).

Per replicate: draw perturbation -> fast_sim TRUE infections (no reporting; Fig-5a scope) ->
new-model score (GNNDet encoder + evidence-BLR head, log1p features) -> record r_hat, 95% CI,
coverage. The GNN graph is ALWAYS the unperturbed training W_avg; for the migration axes only
the DGP mobility (fast_sim destinations) is perturbed -> "the migration assumption is wrong".

Head fit (loads a 3.9 GB grid, ~30 s) is done ONCE per r and reused across all reps.

Usage:
  python sa_run.py --axes baseline --reps 30 --out results_baseline.csv
  python sa_run.py --axes size split --sigmas 0.1 0.25 0.5 --reps 100 --out results_seed.csv
  python sa_run.py --axes migrate migstruct --sigmas 0.1 0.25 0.5 --reps 100 --out results_mig.csv
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, argparse, time, csv, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_sim as F
import perturb as P
import sa_model as M

ROOT = M.ROOT
W_NPY = os.environ.get("W_NPY", os.path.join(ROOT, "data", "W_avg.npy"))
POP = os.environ.get("POP_CSV", os.path.join(ROOT, "data", "pop_new.csv"))
RT_DIR = os.environ.get("RT_DIR", os.path.join(ROOT, "data", "time_varying_rt"))

# 7 clean-build Fig-5a targets and the es whose Rt drives each (matches results_cluster_final)
R_SET = ["0.025", "0.06", "0.1", "0.3", "0.6", "1.0", "2.0"]
ES_MAP = {"0.025": 1, "0.06": 999, "0.1": 1, "0.3": 3019, "0.6": 999, "1.0": 999, "2.0": 3009}
PARAS = (3, 1, 5, 1)          # (Z, Zb, D, Db) latent/infectious gammas
T = 60
SEED_AXES = {"size", "split"}
MIG_AXES = {"migrate", "migstruct"}


def rt_path(r):
    return os.path.join(RT_DIR, f"Rt_array_r-{r}_{ES_MAP[r]}.csv")


def cell_rng(axis, sigma, r):
    """Deterministic per-cell RNG (reproducible across process invocations)."""
    key = f"{axis}|{sigma:.4f}|{r}".encode()
    s = int.from_bytes(hashlib.md5(key).digest()[:8], "little")
    return np.random.default_rng(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", nargs="+", default=["baseline"],
                    choices=["baseline", "size", "split", "migrate", "migstruct"])
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.1, 0.25, 0.5])
    ap.add_argument("--rs", nargs="+", default=R_SET)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--mean-centered", action="store_true", default=True,
                    help="R1-faithful mean-centered log-normal E[factor]=1 (default on)")
    ap.add_argument("--median-centered", dest="mean_centered", action="store_false")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    W = np.load(W_NPY).astype(np.float64)          # dense column-stochastic mobility (DGP)
    pop = np.loadtxt(POP); N = len(pop)
    di0, dp0 = F.precompute_dest(W)                # baseline destination support (seeding axes)

    rows, t0 = [], time.time()
    for r in args.rs:
        head = M.fit_head(r)                        # grid load + BLR fit (~30 s), reused below
        rf = float(r)
        Rt = np.loadtxt(rt_path(r)); Ptx = rf / (Rt + rf)
        for axis in args.axes:
            sigmas = [0.0] if axis == "baseline" else args.sigmas
            for sigma in sigmas:
                prng = cell_rng(axis, sigma, r)
                cov, n = 0, 0
                for rep_i in range(args.reps):
                    sizes = np.array(P.BASE_SIZES, dtype=int)
                    di, dp = di0, dp0
                    if axis == "size":
                        sizes, _ = P.perturb_seed_size(P.BASE_SIZES, sigma, prng, mean_centered=args.mean_centered)
                    elif axis == "split":
                        sizes, _ = P.perturb_seed_split(P.BASE_SIZES, sigma, prng, mean_centered=args.mean_centered)
                    elif axis == "migrate":
                        Wp, _ = P.perturb_migration_rate(W, sigma, prng, mean_centered=args.mean_centered)
                        di, dp = F.precompute_dest(Wp)
                    elif axis == "migstruct":
                        Wp, _ = P.perturb_migration_struct(W, sigma, prng, mean_centered=args.mean_centered)
                        di, dp = F.precompute_dest(Wp)
                    es = int(prng.integers(1, 2**31))
                    A = F.simulate(T, N, P.BASE_LOCS, sizes, rf, Ptx, pop, PARAS, di, dp, es)
                    o = head.score(A)
                    c = int(o["lo"] <= rf <= o["hi"]); cov += c; n += 1
                    rows.append(dict(axis=axis, sigma=sigma, r_true=rf, rep=rep_i, es=es,
                                     r_hat=o["r_hat"], lo=o["lo"], hi=o["hi"], mu=o["mu"],
                                     var=o["var"], cover=c, xsum=o["xsum"],
                                     heldout_rmse=head.rmse, heldout_r2=head.r2, noise=head.noise))
                print(f"[{time.time()-t0:6.0f}s] r={r:<5} axis={axis:9} sigma={sigma:.2f} "
                      f"n={n} cover={cov/n:.2f}", flush=True)
        # incremental save after each r (long jobs)
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)

    print(f"wrote {len(rows)} rows -> {args.out}  in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
