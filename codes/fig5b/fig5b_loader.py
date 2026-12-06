"""
fig5b_loader.py — the Fig-5b binomial-reporting observation layer.

Reusable transforms shared by the sanity check and (later) the retrain:
  - load the local time-varying reporting matrix rho[3142, 60]
  - apply BINOMIAL reporting to a true-infection trajectory over the FULL [0:60)
  - reconstruct the seed from EARLY observed counts / rho_early (~0.125)
  - build model features: window [10:59) -> optional /0.15 rescale -> log1p

Design ref: communications medicine review/Fig5b_Binomial_Reporting_Pipeline.md
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, gzip
import numpy as np

REPO = str(PACKAGE_ROOT)
RHO_CSV = os.environ.get("RHO_CSV", os.path.join(REPO, "data", "fig5b", "reporting_rates_sigmoid_local.csv"))

# window + rates (defaults match the Fig-5a clean-build encoder)
T0, T1 = 10, 59          # model-input window [10:59) -> 49 days == node feature dim
RHO_EARLY = 0.125        # early-window local-sigmoid rate, used for SEED reconstruction
RESCALE = 0.15           # manuscript 69 uniform input magnitude rescale (may be dropped)


def load_rho():
    """Local time-varying reporting rate, shape [3142 counties, 60 days], range 0.10-0.20."""
    return np.loadtxt(RHO_CSV)


def load_true(path):
    """Load a true-infection trajectory NewInf_*.npy.gz -> float64 [3142, 60]."""
    with gzip.open(path, "rb") as f:
        return np.load(f, allow_pickle=True).astype(np.float64)


def binom_report(inf, rho, rng):
    """Stochastic reporting: O_{l,t} ~ Binomial(Inf_{l,t}, rho_{l,t}) over the FULL trajectory."""
    n = np.rint(inf).astype(np.int64)
    return rng.binomial(n, rho).astype(np.float64)


def round_report(inf, rho):
    """Deterministic rounding (the current DGP): round(Inf * rho)."""
    return np.rint(inf * rho).astype(np.float64)


def frac_report(inf, rho):
    """Fractional, unrounded (what the old Fig-5b fed): Inf * rho (near-invertible)."""
    return inf * rho


def reconstruct_seed(obs, rho_early=RHO_EARLY, t_lo=0, t_hi=1):
    """Recover the initial true infection count per county from EARLY observed cases.

    Default = the single seeding day t=0 (obs[:,0]/rho_early), which is nearly UNBIASED at
    rho_early=0.125 (validated: [48,17,53,20] vs true [50,20,50,20]); a wider window t_hi>1
    is more stable to per-draw binomial noise but biases high (includes early growth), and
    rho_early=0.15/0.175 under-recovers by 20-35%. The nonzero entries are the reconstructed
    seed counties + sizes that seed the training simulations.
    """
    return obs[:, t_lo:t_hi].sum(1) / rho_early


def to_features(obs, t0=T0, t1=T1, rescale=RESCALE, log1p=True):
    """Model input: window [t0:t1) -> optional /rescale -> log1p. Returns [3142, t1-t0]."""
    x = obs[:, t0:t1].astype(np.float32)
    if rescale:
        x = x / rescale
    if log1p:
        x = np.log1p(x)
    return x


def footprint_retained(true_inf, obs, t0=T0, t1=T1):
    """Fraction of TRULY-infected county-days in the window that remain observed (>=1).

    This is the quantity R3-2b hinges on for a spatial model: integer observation drops
    the low-count frontier, shrinking the footprint the GNN reads r from.
    """
    tw, ow = true_inf[:, t0:t1], obs[:, t0:t1]
    mask = tw >= 1
    if mask.sum() == 0:
        return float("nan")
    return (ow[mask] >= 1).mean()
