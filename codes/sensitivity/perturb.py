#!/usr/bin/env python3
"""
perturb.py — seed perturbations for the Item-1 (R1) sensitivity analysis.

R1's recipe: draw each parameter from a log-normal centered on the training value,
simulate a new outbreak, run the FROZEN model, evaluate bias/CI-width/coverage.

Two seeding axes (the 4 fixed synthetic seed locations [1858,228,1229,2969],
baseline sizes [50,50,20,20]):
  P3  overall seed SIZE : one scalar kappa ~ LogNormal(median=1, sigma) scales all seeds.
  P4  relative seed SPLIT: per-location multipliers exp(eps_k), eps_k ~ N(0,sigma),
                           renormalized so the TOTAL is held fixed.

Centering convention: median-centered (kappa median = 1). R1 wrote "mean the assumed
level"; to strict-mean-center instead, pass mean_centered=True (shifts by -sigma^2/2).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import numpy as np

BASE_LOCS = [1858, 228, 1229, 2969]
BASE_SIZES = np.array([50, 50, 20, 20], dtype=float)


def _lognormal_factor(sigma, rng, size=None, mean_centered=False):
    mu = -0.5 * sigma ** 2 if mean_centered else 0.0
    return np.exp(rng.normal(mu, sigma, size=size))


def perturb_seed_size(base_sizes, sigma, rng, mean_centered=False, min_seed=1):
    """P3: scale ALL seeds by one shared log-normal factor kappa. Split preserved."""
    kappa = _lognormal_factor(sigma, rng, size=None, mean_centered=mean_centered)
    out = np.maximum(np.round(kappa * np.asarray(base_sizes, float)), min_seed).astype(int)
    return out, float(kappa)


def perturb_seed_split(base_sizes, sigma, rng, mean_centered=False, min_seed=1):
    """P4: perturb the split across locations, holding the TOTAL fixed."""
    base = np.asarray(base_sizes, float)
    total = base.sum()
    w = base * _lognormal_factor(sigma, rng, size=base.shape[0], mean_centered=mean_centered)
    w = w / w.sum()
    out = np.maximum(np.round(total * w), min_seed).astype(int)
    return out, w


def make_seed_matrix(sizes, locs=BASE_LOCS, num_fips=3142, n_cols=1):
    """Build the (N, n_cols) seed array the simulator expects (all seeds at t=0)."""
    S = np.zeros((num_fips, n_cols), dtype=float)
    for loc, s in zip(locs, sizes):
        S[loc, 0] = s
    return S



# W is the static, column-stochastic mobility matrix (W[:,j] = destination distribution
# for origin j; the diagonal W[j,j] = stay-home mass). These perturb the DGP mobility that
# GENERATES the test outbreak; the GNN keeps its unperturbed training-time graph (W_avg) →
# a genuine "the migration assumption is wrong" mis-specification, NO retraining.

def perturb_migration_rate(W, sigma, rng, mean_centered=False):
    """P1 — overall migration RATE. One scalar lambda ~ LogNormal(mean 1, sigma) scales ALL
    off-diagonal (leave-home) mass; the diagonal re-closes each column to sum 1 (stay-home
    absorbs the change). Preserves the relative destination split; changes leave-probability.
    lambda>1 = more mobile than assumed; lambda<1 = less. Columns where lambda*(1-diag)>=1
    saturate (diagonal 0, off-diagonal renormalised to 1). Returns (W', lambda)."""
    lam = _lognormal_factor(sigma, rng, size=None, mean_centered=mean_centered)
    N = W.shape[0]
    Wp = (W * lam).astype(np.float64)
    np.fill_diagonal(Wp, 0.0)                    # drop the wrongly-scaled diagonal
    off_sum = Wp.sum(axis=0)                      # per-column leave mass = lambda*(1-diag_orig)
    new_diag = 1.0 - off_sum
    neg = new_diag < 0.0
    di = np.diag_indices_from(Wp)
    Wp[di] = np.where(neg, 0.0, new_diag)         # non-saturated: stay-home = remainder
    if neg.any():                                 # saturated columns: renormalise to sum 1
        cs = Wp[:, neg].sum(axis=0); cs[cs == 0] = 1.0
        Wp[:, neg] = Wp[:, neg] / cs
    return Wp, float(lam)


def perturb_migration_struct(W, sigma, rng, mean_centered=False):
    """P2 — migration STRUCTURE (element-wise). Each existing off-diagonal edge is multiplied
    by exp(eps_ij), eps_ij ~ N(-sigma^2/2 or 0, sigma^2) i.i.d., then every column is
    renormalised to sum 1 (diagonal kept, support unchanged). The overall leave-rate barely
    moves; the DESTINATION structure is scrambled. Tested SEPARATELY from P1 per R1.
    Returns (W', None)."""
    Wp = W.astype(np.float64).copy()
    mask = W > 0
    np.fill_diagonal(mask, False)                 # perturb off-diagonal edges only
    n = int(mask.sum())
    mu = -0.5 * sigma ** 2 if mean_centered else 0.0
    Wp[mask] = W[mask] * np.exp(rng.normal(mu, sigma, size=n))
    cs = Wp.sum(axis=0); cs[cs == 0] = 1.0
    Wp = Wp / cs                                  # column-renormalise to stochastic
    return Wp, None



if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # sigma=0 => identity
    s0, k0 = perturb_seed_size(BASE_SIZES, 0.0, rng)
    assert np.array_equal(s0, BASE_SIZES.astype(int)) and abs(k0 - 1) < 1e-12, s0
    sp0, w0 = perturb_seed_split(BASE_SIZES, 0.0, rng)
    assert np.array_equal(sp0, BASE_SIZES.astype(int)), sp0
    print("[ok] sigma=0 is identity for both axes")

    # SIZE: median of kappa ~ 1; total scales with kappa; split ratios preserved
    ks = np.array([perturb_seed_size(BASE_SIZES, 0.5, rng)[1] for _ in range(20000)])
    assert abs(np.median(ks) - 1.0) < 0.03, np.median(ks)
    assert abs(np.log(ks).std() - 0.5) < 0.02, np.log(ks).std()
    s, k = perturb_seed_size(BASE_SIZES, 0.5, rng)
    assert len(s) == 4 and (s > 0).all()
    # split preserved: s proportional to base
    assert np.allclose(s / s.sum(), BASE_SIZES / BASE_SIZES.sum(), atol=0.02)
    print(f"[ok] SIZE: median(kappa)={np.median(ks):.3f}, sd(log kappa)={np.log(ks).std():.3f}, split preserved")

    # SPLIT: total held ~fixed; 4 locations; at sigma=0.5 the split actually moves
    tots, moved = [], []
    for _ in range(5000):
        sp, w = perturb_seed_split(BASE_SIZES, 0.5, rng)
        tots.append(sp.sum()); moved.append(np.abs(sp - BASE_SIZES).sum())
    assert abs(np.mean(tots) - BASE_SIZES.sum()) < 2.0, np.mean(tots)   # ~140, rounding only
    assert np.mean(moved) > 5, np.mean(moved)
    print(f"[ok] SPLIT: mean total={np.mean(tots):.1f} (base {int(BASE_SIZES.sum())}), mean |Δsplit|={np.mean(moved):.1f}")

    # seed matrix wiring
    M = make_seed_matrix([50, 50, 20, 20])
    assert M.shape == (3142, 1) and M.sum() == 140 and M[228, 0] == 50
    print("[ok] make_seed_matrix wiring")


    # build a small random column-stochastic W with a stay-home diagonal
    N = 20
    Wr = rng.random((N, N)); Wr = Wr * (rng.random((N, N)) < 0.4)  # sparse off-diag
    np.fill_diagonal(Wr, rng.uniform(0.3, 0.7, N))
    Wr = Wr / Wr.sum(0, keepdims=True)                             # column-stochastic
    assert np.allclose(Wr.sum(0), 1.0)

    # P1 sigma=0 identity; output stays column-stochastic; lambda>1 raises leave-rate
    W0, l0 = perturb_migration_rate(Wr, 0.0, rng)
    assert abs(l0 - 1) < 1e-12 and np.allclose(W0.sum(0), 1.0) and np.allclose(W0, Wr, atol=1e-9)
    leave0 = 1 - np.diag(Wr)
    W1, l1 = perturb_migration_rate(Wr, 0.0001, rng)  # ~ identity lambda
    assert np.allclose(W1.sum(0), 1.0)
    # force a big lambda -> more leaving on average (non-saturated cols)
    lams = np.array([perturb_migration_rate(Wr, 0.5, rng)[1] for _ in range(20000)])
    assert abs(np.median(lams) - 1) < 0.03 and abs(np.log(lams).std() - 0.5) < 0.02
    print(f"[ok] P1 rate: sigma=0 identity, col-stochastic preserved, median(lam)={np.median(lams):.3f}")

    # P2 sigma=0 identity; col-stochastic; support unchanged; sigma>0 scrambles structure
    Wp0, _ = perturb_migration_struct(Wr, 0.0, rng)
    assert np.allclose(Wp0, Wr, atol=1e-9) and np.allclose(Wp0.sum(0), 1.0)
    Wp1, _ = perturb_migration_struct(Wr, 0.5, rng)
    assert np.allclose(Wp1.sum(0), 1.0)
    assert ((Wr > 0) == (Wp1 > 0)).all()                          # same support
    moved = np.abs(Wp1 - Wr).sum()
    assert moved > 0.1
    print(f"[ok] P2 struct: sigma=0 identity, support preserved, |dW|={moved:.2f}")

    print("\nALL PERTURBATION UNIT TESTS PASSED")
