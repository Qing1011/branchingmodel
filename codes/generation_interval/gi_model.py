"""Implied generation-interval distribution of the spatial branching-process model.

The manuscript's branching process does not specify a generation-interval
distribution directly. It instead draws, for each infected individual,

    z ~ Gamma(latent_shape, latent_scale)         # latency period, days
    d ~ Gamma(infectious_shape, infectious_scale) # infectious period, days

and places each of that individual's secondary infections at

    tau = z + v * d,   v ~ Uniform[0, 1)

so the generation interval is the *implied* distribution of ``tau``. The
simulation code additionally rounds the infection day upwards, i.e. it uses
``ceil(tau)``, so the realised (discrete) generation interval is one day
coarser than the continuous quantity.

This module provides the sampling and the closed-form moments of ``tau`` so the
implied distribution can be reported and plotted. It performs no file I/O; see
``make_gi_figure.py`` for the command-line entry point.

Reviewer 3 (point 2a) observed that because ``d`` is drawn independently of the
number of secondary infections, an individual with a longer infectious period
transmits at a lower instantaneous rate. ``rate_by_infectious_period`` and
``conditional_gi_moments`` quantify that observation.
"""

from __future__ import annotations
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader


import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Manuscript values: latency Gamma(shape 3, scale 1), infectious Gamma(shape 5,
# scale 1). Confirmed against the simulation code, which calls
# ``rng.gamma(3.0, 1.0, n) + rng.random(n) * rng.gamma(5.0, 1.0, n)``.
LATENT_SHAPE = 3.0
LATENT_SCALE = 1.0
INFECTIOUS_SHAPE = 5.0
INFECTIOUS_SCALE = 1.0

# Serial interval supplied to EpiEstim in the manuscript's inference step.
EPIESTIM_SI_MEAN = 5.5
EPIESTIM_SI_SD = 2.5


@dataclass(frozen=True)
class GammaParams:
    """Shape and scale of a Gamma distribution, in days."""

    shape: float
    scale: float

    @property
    def mean(self) -> float:
        """Return the distribution mean."""
        return self.shape * self.scale

    @property
    def var(self) -> float:
        """Return the distribution variance."""
        return self.shape * self.scale**2

    @property
    def second_moment(self) -> float:
        """Return E[X^2]."""
        return self.var + self.mean**2


@dataclass(frozen=True)
class GenerationIntervalSample:
    """One Monte-Carlo sample of the implied generation interval.

    Attributes:
        latent: Latency periods ``z`` in days.
        infectious: Infectious periods ``d`` in days.
        position: Uniform positions ``v`` within the infectious period.
        tau_continuous: Generation intervals ``z + v * d`` in days.
        tau_days: Generation intervals as realised by the simulator,
            ``ceil(z + v * d)``, in whole days.
    """

    latent: np.ndarray
    infectious: np.ndarray
    position: np.ndarray
    tau_continuous: np.ndarray
    tau_days: np.ndarray


def sample_generation_intervals(
    n_draws: int,
    latent: GammaParams | None = None,
    infectious: GammaParams | None = None,
    seed: int = 20260909,
) -> GenerationIntervalSample:
    """Draw ``n_draws`` generation intervals from the model's construction.

    Args:
        n_draws: Number of independent transmission events to simulate.
        latent: Latency-period Gamma parameters. Defaults to the manuscript's
            Gamma(3, 1).
        infectious: Infectious-period Gamma parameters. Defaults to the
            manuscript's Gamma(5, 1).
        seed: Seed for the random generator, so the figure is reproducible.

    Returns:
        A :class:`GenerationIntervalSample` holding the component draws and both
        the continuous and the day-discretised generation intervals.
    """
    latent = latent or GammaParams(LATENT_SHAPE, LATENT_SCALE)
    infectious = infectious or GammaParams(INFECTIOUS_SHAPE, INFECTIOUS_SCALE)
    rng = np.random.default_rng(seed)

    logger.info(
        "sampling %d generation intervals: latent Gamma(%g, %g), infectious Gamma(%g, %g)",
        n_draws,
        latent.shape,
        latent.scale,
        infectious.shape,
        infectious.scale,
    )

    z = rng.gamma(latent.shape, latent.scale, n_draws)
    d = rng.gamma(infectious.shape, infectious.scale, n_draws)
    v = rng.random(n_draws)
    tau = z + v * d

    return GenerationIntervalSample(
        latent=z,
        infectious=d,
        position=v,
        tau_continuous=tau,
        tau_days=np.ceil(tau),
    )


def analytic_moments(
    latent: GammaParams | None = None,
    infectious: GammaParams | None = None,
) -> dict[str, float]:
    """Return closed-form moments of the continuous generation interval.

    With ``tau = z + v * d`` and ``z``, ``d``, ``v`` mutually independent,

        E[tau]   = E[z] + E[d] / 2
        Var[tau] = Var[z] + E[v^2] E[d^2] - (E[v] E[d])^2
                 = Var[z] + E[d^2] / 3 - (E[d] / 2)^2

    Args:
        latent: Latency-period Gamma parameters.
        infectious: Infectious-period Gamma parameters.

    Returns:
        Mapping with the mean, variance and standard deviation of ``tau``.
    """
    latent = latent or GammaParams(LATENT_SHAPE, LATENT_SCALE)
    infectious = infectious or GammaParams(INFECTIOUS_SHAPE, INFECTIOUS_SCALE)

    mean = latent.mean + infectious.mean / 2.0
    var = latent.var + infectious.second_moment / 3.0 - (infectious.mean / 2.0) ** 2
    return {"mean": mean, "var": var, "sd": float(np.sqrt(var))}


def gamma_from_moments(mean: float, sd: float) -> GammaParams:
    """Return the Gamma parameters matching a target mean and standard deviation.

    Args:
        mean: Target mean in days.
        sd: Target standard deviation in days.

    Returns:
        The moment-matched :class:`GammaParams`.
    """
    scale = sd**2 / mean
    return GammaParams(shape=mean / scale, scale=scale)


def gamma_pdf(x: np.ndarray, params: GammaParams) -> np.ndarray:
    """Evaluate a Gamma probability density without a SciPy dependency.

    Args:
        x: Points at which to evaluate the density, in days.
        params: Gamma shape and scale.

    Returns:
        Density values, zero for non-positive ``x``.
    """
    from math import lgamma

    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    positive = x > 0
    a, b = params.shape, params.scale
    log_pdf = (
        (a - 1.0) * np.log(x[positive])
        - x[positive] / b
        - lgamma(a)
        - a * np.log(b)
    )
    out[positive] = np.exp(log_pdf)
    return out


def rate_by_infectious_period(
    sample: GenerationIntervalSample, n_bins: int = 12
) -> dict[str, np.ndarray]:
    """Quantify Reviewer 3's artefact: instantaneous rate falls with ``d``.

    An individual producing ``k`` secondary infections spreads them uniformly
    over ``d`` days, so their instantaneous transmission rate is ``k / d``. The
    expected rate therefore scales as ``E[k] * E[1 / d]`` within a stratum of
    ``d``, while ``E[k]`` itself does not depend on ``d`` at all, because the
    offspring count is drawn independently of the infectious period.

    Args:
        sample: A Monte-Carlo sample of the construction.
        n_bins: Number of equal-count strata of the infectious period.

    Returns:
        Mapping with the stratum midpoints (``infectious_period``), the relative
        instantaneous rate per unit offspring (``relative_rate``), and the mean
        generation interval within each stratum (``mean_gi``).
    """
    d = sample.infectious
    tau = sample.tau_continuous
    edges = np.quantile(d, np.linspace(0.0, 1.0, n_bins + 1))
    edges[-1] += 1e-9
    idx = np.digitize(d, edges[1:-1])

    mids, rates, mean_gi = [], [], []
    for k in range(n_bins):
        in_bin = idx == k
        if not in_bin.any():
            continue
        mids.append(float(d[in_bin].mean()))
        rates.append(float((1.0 / d[in_bin]).mean()))
        mean_gi.append(float(tau[in_bin].mean()))

    logger.info("stratified the infectious period into %d equal-count bins", len(mids))
    return {
        "infectious_period": np.array(mids),
        "relative_rate": np.array(rates),
        "mean_gi": np.array(mean_gi),
    }


def conditional_gi_moments(
    sample: GenerationIntervalSample, quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
) -> dict[str, float]:
    """Summarise how the generation interval depends on the infectious period.

    Args:
        sample: A Monte-Carlo sample of the construction.
        quantiles: Infectious-period quantiles at which to report the
            conditional mean generation interval.

    Returns:
        Mapping with the correlation between ``d`` and ``tau`` and the
        conditional mean generation interval near each requested quantile.
    """
    d, tau = sample.infectious, sample.tau_continuous
    out: dict[str, float] = {
        "corr_infectious_gi": float(np.corrcoef(d, tau)[0, 1]),
    }
    for q in quantiles:
        centre = float(np.quantile(d, q))
        window = np.abs(d - centre) < 0.25
        out[f"mean_gi_at_d_q{int(q * 100):02d}"] = float(tau[window].mean())
        out[f"d_q{int(q * 100):02d}"] = centre
    return out


def summarise(sample: GenerationIntervalSample) -> dict[str, float]:
    """Return the headline statistics reported in the manuscript and reply.

    Args:
        sample: A Monte-Carlo sample of the construction.

    Returns:
        Mapping of Monte-Carlo and analytic summaries of the implied generation
        interval, for both the continuous and the discretised version.
    """
    tau, tau_d = sample.tau_continuous, sample.tau_days
    analytic = analytic_moments()
    stats = {
        "n_draws": int(tau.size),
        "continuous_mean": float(tau.mean()),
        "continuous_sd": float(tau.std(ddof=1)),
        "continuous_median": float(np.median(tau)),
        "continuous_q025": float(np.quantile(tau, 0.025)),
        "continuous_q975": float(np.quantile(tau, 0.975)),
        "analytic_mean": analytic["mean"],
        "analytic_sd": analytic["sd"],
        "discrete_mean": float(tau_d.mean()),
        "discrete_sd": float(tau_d.std(ddof=1)),
        "discrete_median": float(np.median(tau_d)),
        "epiestim_si_mean": EPIESTIM_SI_MEAN,
        "epiestim_si_sd": EPIESTIM_SI_SD,
    }
    stats.update(conditional_gi_moments(sample))
    logger.info(
        "implied GI: continuous mean %.3f d (sd %.3f), as-simulated mean %.3f d (sd %.3f)",
        stats["continuous_mean"],
        stats["continuous_sd"],
        stats["discrete_mean"],
        stats["discrete_sd"],
    )
    return stats
