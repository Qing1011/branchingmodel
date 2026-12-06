#!/usr/bin/env python3
"""
r_prior.py — THE SINGLE SOURCE OF TRUTH for the training prior on `r` and the test grid.

WHY THIS FILE EXISTS.  Until 2026-08-06 the prior lived in two places that could not see each
other: `gen_dataset_jhu.py` read R_LO/R_HI from the environment (so it could be changed silently)
while `eval_jhu.py` HARD-CODED `R_LO, R_HI = 0.025, 20.0` and every downstream script imported it
from there (`calib_diagnostic.py:132`, `m_sweep.py:146`).  Generate at one prior, evaluate against
another, and NOTHING fails — you simply get a `ci_truncated_to_prior`, a `sd_logr` and a
posterior/prior ratio computed against a prior the model never saw.  That is the same failure
class as the M bug fixed on 2026-08-01 (a set built at the wrong M is indistinguishable from a
right one), and it is worse, because the prior is the denominator of the headline claim.

Everything now reads this module.  Set the prior ONCE, in the environment, and the generator, the
evaluator, the calibration diagnostic and the M sweep all agree by construction.

    R_LO, R_HI   the log-uniform training prior on r          (default 0.025, 20.0)
    R_TEST       the replicated coverage grid, comma-separated (default: derived, see below)
    N_RTEST      number of rungs when R_TEST is derived        (default 10)

★ WHY YOU WOULD NARROW IT (the 2026-08-06 analysis; HANDOFF §2m).  For this model

        width(log r) = 3.73 x RMSE_heldout(log r)        [epistemic is 0.11% of predictive var,
        RMSE^2       = (1 - R^2) . Var_prior[log r]       so more data buys 0.055%]

so the interval width has exactly two inputs: the prior's variance, which is a choice, and R^2,
which is physics.  At the shipped log-uniform[0.025, 20] the calibration slope (which equals R^2
for a shrinkage estimator, measured 0.396 vs R^2 0.397) is 0.72 for r <= 1 and +0.07 for r >= 2:
the top 45% of the prior's log-support has NO resolving power, the predicted median there is
non-monotone, and that dead region supplies 52% of all squared bias.  Because the head is
homoscedastic (width CV 0.167%, and a heteroscedastic head is indistinguishable on test NLPD —
§2k-2 D), that bias is charged to EVERY input, including the real JHU record.

⚠⚠ AND THE HONEST OTHER HALF, WHICH MUST TRAVEL WITH IT.  Narrowing the prior narrows the
interval but LOWERS the posterior/prior sd ratio's information content: projected 0.76 -> ~0.88,
i.e. a narrower band that removes a SMALLER fraction of its prior.  Report both numbers, name the
prior in the caption, and re-run `calib_diagnostic.py`'s data-free matched-null band under the new
prior before claiming the centre is still informative (project rule 1: every claim gets a matched
null).  A narrower interval that is not accompanied by these two disclosures is prior-rigging and
a referee will say so.

⚠ BACKWARD COMPATIBILITY IS EXACT.  With no environment set this module reproduces the shipped
configuration byte for byte, INCLUDING the legacy test grid, which is NOT the evenly log-spaced
grid the derivation rule would produce for [0.025, 20].  Anything re-run against
`models/det_tv_jhu.pt` (M=200) or `models/det_tv_jhu_m300.pt` (M=300) therefore keeps its numbers.

⚠ CHANGING R_TEST CHANGES THE SIMULATION SEEDS.  `gen_dataset_jhu.py` sets the per-outbreak seed
to `ES0 + si*100000 + gi` where `si` is the POSITION in this list, so a different grid is a
different set of realisations, not a re-labelling.  `m_sweep.py`'s bit-for-bit array check against
an existing `sim_out*/` only holds within one grid.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os

import numpy as np

# The shipped grid.  Hand-chosen (round numbers, ~uniform in log except two steps), NOT the
# output of the derivation rule below — hence the special case in `default_grid`.
LEGACY_PRIOR = (0.025, 20.0)
LEGACY_GRID = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]


def default_grid(lo, hi, n=10):
    """Evenly log-spaced coverage grid over the prior, rounded to 3 significant figures.

    Even spacing is deliberate: `coverage_overall` is then a prior-weighted average rather than a
    number whose value depends on where the rungs happen to bunch up.  Rounding to 3 s.f. leaves
    the endpoints exact, and the residual unevenness is 1.4%.
    """
    if (float(lo), float(hi)) == LEGACY_PRIOR:
        return list(LEGACY_GRID)
    return [float(f"{v:.3g}") for v in np.exp(np.linspace(np.log(lo), np.log(hi), n))]


R_LO = float(os.environ.get("R_LO", LEGACY_PRIOR[0]))
R_HI = float(os.environ.get("R_HI", LEGACY_PRIOR[1]))
if not (0 < R_LO < R_HI):
    raise ValueError(f"need 0 < R_LO < R_HI, got R_LO={R_LO}, R_HI={R_HI}")

N_RTEST = int(os.environ.get("N_RTEST", "10"))
_env_grid = os.environ.get("R_TEST", "").strip()
R_TEST = ([float(v) for v in _env_grid.replace(",", " ").split()] if _env_grid
          else default_grid(R_LO, R_HI, N_RTEST))
R_TEST_FROM_ENV = bool(_env_grid)

# sd of log r under log-uniform[R_LO, R_HI].  This is the denominator of the "posterior / prior"
# ratio that grades the model WEAKLY INFORMATIVE, so it must track the prior actually trained on.
PRIOR_SD_LOGR = (np.log(R_HI) - np.log(R_LO)) / np.sqrt(12.0)

IS_LEGACY = (R_LO, R_HI) == LEGACY_PRIOR and R_TEST == LEGACY_GRID


# THE SECOND PRIOR — `r_post` (TWO_PHASE_PLAN §4b).  Defaults to the first, so with R_LO2/R_HI2
# unset EVERYTHING below is identical to the single-prior configuration and the single-phase path
# is untouched.
#
# WHY r_post NEEDS ITS OWN, WIDER PRIOR.  The estimator saturates 12-21% of the log-span below the
# top of whatever prior it is trained on — the measured wall at log-U[0.025, 2] is r > 1.2.  Post-
# lockdown dispersion is expected HIGHER than pre-lockdown (restricted, more homogeneous contacts
# => less overdispersion), and the manuscript-era figure for it is ~1.3, which sits at the 90th
# percentile of [0.025, 2] and ABOVE that wall.  A censored r_post would be reported as ~1.2
# whatever it really is — and censoring it downward UNDERSTATES P(r_post > r_pre), which is the
# very quantity R3-3 asks for.  The design would be biased against its own finding.
#

#    review, NOT a target.  It is used here only to argue that the design must be ABLE to represent
#    that region, not that the answer is known.)
#
# THE PRICE, WHICH MUST BE DISCLOSED, NOT HIDDEN.  Asymmetric priors make the prior value of
# P(r_post > r_pre) differ from 0.5:  0.586 at [0.025, 5], 0.672 at [0.025, 20].  `prior_p_greater`
# below computes it in closed form, and eval_two_phase.py reports it next to the posterior.  A
# posterior of 0.60 against a prior of 0.586 is nearly uninformative and must not be quoted alone.
#
# Cost in width: Var[log r_post] rises 1.46x at [0.025, 5], so r_post's interval is 1.21x wider at
# equal R^2 (width = 3.73 x sqrt((1-R^2) Var_prior), §2m).  r_pre is left on [0.025, 2] precisely
# so it stays comparable with the shipped arms — gate 4 and the M-marginalisation both need that.
R_LO2 = float(os.environ.get("R_LO2", R_LO))
R_HI2 = float(os.environ.get("R_HI2", R_HI))
if not (0 < R_LO2 < R_HI2):
    raise ValueError(f"need 0 < R_LO2 < R_HI2, got R_LO2={R_LO2}, R_HI2={R_HI2}")

_env_grid2 = os.environ.get("R_TEST2", "").strip()
R_TEST2 = ([float(v) for v in _env_grid2.replace(",", " ").split()] if _env_grid2
           else (list(R_TEST) if (R_LO2, R_HI2) == (R_LO, R_HI)
                 else default_grid(R_LO2, R_HI2, N_RTEST)))
PRIOR_SD_LOGR2 = (np.log(R_HI2) - np.log(R_LO2)) / np.sqrt(12.0)
ASYMMETRIC = (R_LO2, R_HI2) != (R_LO, R_HI)


def prior_p_greater(lo1=None, hi1=None, lo2=None, hi2=None):
    """Prior P(r_post > r_pre) for independent log-uniform priors — the reference the posterior
    must be quoted against.

    log r_pre ~ U(a1, b1), log r_post ~ U(a2, b2) independent.  P(V > U) for independent uniforms
    is the overlap integral below; it is exactly 0.5 when the two priors coincide.
    """
    a1, b1 = np.log(lo1 if lo1 else R_LO), np.log(hi1 if hi1 else R_HI)
    a2, b2 = np.log(lo2 if lo2 else R_LO2), np.log(hi2 if hi2 else R_HI2)
    # P(V > U) = E_U[ (b2 - max(U, a2))^+ / (b2 - a2) ], U ~ Unif(a1, b1) — integrate on a fine grid
    u = np.linspace(a1, b1, 200001)
    p = np.clip(b2 - np.maximum(u, a2), 0.0, b2 - a2) / (b2 - a2)
    return float(np.trapezoid(p, u) / (b1 - a1)) if hasattr(np, "trapezoid") else \
        float(np.trapz(p, u) / (b1 - a1))


def describe2():
    """One line for job logs when the two parameters have different priors."""
    if not ASYMMETRIC:
        return "r_post prior: SAME as r_pre (symmetric); prior P(r_post > r_pre) = 0.500"
    grid = ", ".join(f"{r:g}" for r in R_TEST2)
    return (f"r_post ~ log-uniform[{R_LO2:g}, {R_HI2:g}]  sd(log r)={PRIOR_SD_LOGR2:.3f}  "
            f"Var={PRIOR_SD_LOGR2**2:.3f} | grid ({len(R_TEST2)}): {grid}\n"
            f"  ⚠ ASYMMETRIC PRIORS -> prior P(r_post > r_pre) = {prior_p_greater():.3f}, NOT 0.5. "
            f"Quote the posterior against THIS number.")

# A grid rung outside the prior is not covered by any training outbreak, so its coverage row is an
# extrapolation.  That is exactly the r = 10 / r = 20 situation the shipped model reports as
# broken — legitimate as a disclosed OOD probe, a silent error otherwise.  Warn, never fail.
_out = [r for r in R_TEST if r < R_LO - 1e-12 or r > R_HI + 1e-12]


def describe():
    """One line for job logs.  A dataset built at the wrong prior is otherwise invisible."""
    grid = ", ".join(f"{r:g}" for r in R_TEST)
    src = "R_TEST env" if R_TEST_FROM_ENV else ("shipped grid" if IS_LEGACY else "derived")
    s = (f"r ~ log-uniform[{R_LO:g}, {R_HI:g}]  sd(log r)={PRIOR_SD_LOGR:.3f}  "
         f"Var={PRIOR_SD_LOGR**2:.3f} | test grid ({src}, {len(R_TEST)}): {grid}")
    if _out:
        s += ("\n  ⚠ OUTSIDE THE PRIOR (extrapolation rows, disclose them): "
              + ", ".join(f"{r:g}" for r in _out))
    return s


if __name__ == "__main__":
    print(describe())
    print("  " + describe2())
    print(f"  legacy configuration: {IS_LEGACY}")
