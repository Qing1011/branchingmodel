#!/usr/bin/env python3
"""
renewal_nb.py
=============
The comparator method: renewal process with a negative-binomial offspring
likelihood (Zhang, Britton & Zhou 2022, PLoS Comput Biol 18(12):e1010078),
used to estimate the dispersion parameter r (= k) and reproduction number R
from an incidence time series.

This is a self-contained, MCMC-free re-implementation. Because the model has
only two parameters (R, k) with flat priors, the posterior is evaluated
directly on a (k, R) grid -- giving the MAP and a 95% highest-posterior-density
(HPD) credible interval without PyMC3/Theano. (The original repo obtains the
same objects via pm.sample + az.hdi.)

Model
-----
    FOI[t]   = sum_s  w_s * Inc[t-s]                      # force of infection
    Inc[t] ~ NegBin( n = k*FOI[t], p = k/(R+k) )         # NB offspring likelihood
        =>  E[Inc[t]]   = R * FOI[t]                      # renewal equation
            Var[Inc[t]] = E[Inc[t]] * (1 + R/k)          # k identified by overdispersion

The generation interval w_s is ASSUMED known (it is an input, never estimated).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import numpy as np
from scipy.stats import nbinom, gamma
from scipy.signal import convolve


# Generation interval

def gi_from_simulator(K=40, n=4_000_000, seed=0):
    """Discretised generation interval matched to the metapopulation simulator:
    delay = ceil( Gamma(shape=3, scale=1) + U(0,1) * Gamma(shape=5, scale=1) ).
    Returns w_s for s = 1..K (normalised). mean ~6.0 d, sd ~2.6 d."""
    rng = np.random.default_rng(seed)
    L = rng.gamma(3.0, 1.0, n)
    I = rng.gamma(5.0, 1.0, n)
    g = np.ceil(L + rng.random(n) * I).astype(int)
    w = np.bincount(g, minlength=K + 1)[1:K + 1].astype(float)
    return w / w.sum()

def gi_from_gamma(mean_gt, sd_gt, K=40):
    """Discretised gamma generation interval, exactly as the original repo's
    gamma2discrete (corrected shape = (mean/sd)**2)."""
    shape = (mean_gt / sd_gt) ** 2
    rate = shape / mean_gt
    w = np.zeros(K + 1)
    for s in range(1, K + 1):
        w[s] = gamma.cdf(s + 0.5, shape, scale=1 / rate) - gamma.cdf(s - 0.5, shape, scale=1 / rate)
    return (w / w.sum())[1:]


# Estimator

def _foi(series, w):
    pad = np.concatenate((np.zeros(len(w)), series))
    return convolve(pad, w, mode="full")[:len(pad)][len(w):]

def fit_renewal_nb(inc_series, w, t0=10, t1=59,
                   k_grid=None, r_grid=None, R_fixed=None):
    """Fit (R, k) over one or more incidence series by pooling the NB log-likelihood.

    inc_series : 1-D array (single series) OR list of 1-D arrays (pooled).
    w          : discretised generation interval (w_s, s=1..K).
    t0, t1     : likelihood evaluation window [t0, t1).
    R_fixed    : if given (e.g. 2.5), R is treated as KNOWN and only k is estimated
                 (grid collapses to that single R). This makes the comparison to the
                 GNN fair -- the GNN is trained on R=2.5 data, so it too "knows" R.
    Returns dict: k_map (MAP), k_med (posterior median), k_lo, k_hi (95% HPD),
                  R_map, n_points.
    """
    if k_grid is None:
        k_grid = np.exp(np.linspace(np.log(0.005), np.log(80), 110))
    if r_grid is None:
        r_grid = np.array([R_fixed]) if R_fixed is not None else np.linspace(0.3, 6.0, 70)
    if np.ndim(inc_series[0]) == 0:
        inc_series = [np.asarray(inc_series, float)]

    obs, foi = [], []
    for s in inc_series:
        s = np.asarray(s, float)
        f = _foi(s, w)
        idx = np.arange(t0, min(t1, len(s)))
        m = f[idx] > 0
        obs.append(np.round(s[idx][m]))
        foi.append(f[idx][m])
    obs = np.concatenate(obs); foi = np.concatenate(foi)
    if len(obs) < 3:
        return dict(k_map=np.nan, k_med=np.nan, k_lo=np.nan, k_hi=np.nan, R_map=np.nan, n_points=len(obs))

    LL = np.empty((len(k_grid), len(r_grid)))
    for i, k in enumerate(k_grid):
        n = foi * k
        for j, R in enumerate(r_grid):
            LL[i, j] = np.sum(nbinom.logpmf(obs, n, k / (R + k)))
    Lf = np.exp(LL - LL.max())
    i, j = np.unravel_index(Lf.argmax(), Lf.shape)
    marg = Lf.sum(1); marg /= marg.sum()               # marginal posterior over k (flat prior)
    cdf = np.cumsum(marg); k_med = float(k_grid[np.searchsorted(cdf, 0.5)])
    order = np.argsort(marg)[::-1]                       # 95% HPD set
    n_incl = int(np.searchsorted(np.cumsum(marg[order]), 0.95)) + 1
    sel = np.sort(order[:n_incl])
    return dict(k_map=float(k_grid[i]), k_med=k_med, k_lo=float(k_grid[sel.min()]),
                k_hi=float(k_grid[sel.max()]), R_map=float(r_grid[j]),
                n_points=int(len(obs)))


# Aggregation levels

SEED_COUNTIES = [1858, 228, 1229, 2969]   # NY, Santa Clara, Suffolk MA, King WA

def aggregate(observed_NT, level):
    """observed_NT: (N_locations, T) observed incidence.
    level: 'national' | 'outbreak-cities' | 'all-locations'.
    Returns a list of incidence series to pool in fit_renewal_nb."""
    A = np.asarray(observed_NT, float)
    if level == "national":
        return [A.sum(0)]
    if level == "outbreak-cities":
        return [A[SEED_COUNTIES, :].sum(0)]
    if level == "all-locations":
        return [A[c, :] for c in range(A.shape[0]) if A[c].sum() > 0]
    raise ValueError(level)
