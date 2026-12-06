"""Drawing routines for the implied generation-interval figures.

Kept separate from :mod:`gi_model` (which owns the maths) and from the
command-line entry points (which own file I/O), so the same panels can be drawn
either as a standalone Supplementary figure or side by side.

All text is placed in legends rather than annotated onto the axes, so nothing
overlaps the plotted density.
"""

from __future__ import annotations
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader


import logging

import numpy as np

from gi_model import (
    EPIESTIM_SI_MEAN,
    EPIESTIM_SI_SD,
    gamma_from_moments,
    gamma_pdf,
    rate_by_infectious_period,
)

logger = logging.getLogger(__name__)

TEAL = "#1B7B7B"
CORAL = "#D1495B"
SLATE = "#3D4A5C"
GREY = "#9AA5B1"

RC_PARAMS = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
}


def draw_implied_gi(
    ax,
    sample,
    stats: dict[str, float],
    x_max: float = 18.0,
    show_gamma_fit: bool = False,
) -> None:
    """Draw the implied generation-interval distribution on ``ax``.

    Shows the Monte-Carlo histogram of ``tau = z + v * d``, the serial-interval
    distribution supplied to EpiEstim, and a vertical line at the mean. Every
    label sits in the legend, which is placed in the upper right where the
    density has already decayed.

    The moment-matched Gamma density is off by default. The histogram already
    *is* the implied distribution, so a curve fitted to its own mean and
    standard deviation adds no evidence, and plotting it next to the EpiEstim
    density puts two near-identical curves on the panel and invites the reader
    to look for a difference that carries no meaning. The EpiEstim density is
    the one that earns its place: it is specified independently of the
    simulation, so its near-coincidence with the histogram is the result.

    Args:
        ax: Matplotlib axes to draw into.
        sample: Monte-Carlo sample from ``sample_generation_intervals``.
        stats: Summary statistics from ``summarise``.
        x_max: Upper limit of the horizontal axis, in days.
        show_gamma_fit: Also draw the Gamma density matched to the implied
            distribution's own moments.
    """
    tau = sample.tau_continuous
    grid = np.linspace(0.0, x_max, 600)

    density, edges = np.histogram(
        tau, bins=np.arange(0.0, x_max + 0.5, 0.5), density=True
    )
    bars = ax.bar(
        edges[:-1],
        density,
        width=np.diff(edges),
        align="edge",
        color=TEAL,
        alpha=0.35,
        linewidth=0,
        label="Implied generation interval",
    )

    matched = gamma_from_moments(stats["continuous_mean"], stats["continuous_sd"])
    pdf_matched = gamma_pdf(grid, matched)
    line_fit = None
    if show_gamma_fit:
        (line_fit,) = ax.plot(
            grid,
            pdf_matched,
            color=SLATE,
            linewidth=1.5,
            label=(
                f"Gamma fit: {stats['continuous_mean']:.1f} d, "
                f"SD {stats['continuous_sd']:.1f} d"
            ),
        )

    epiestim = gamma_from_moments(EPIESTIM_SI_MEAN, EPIESTIM_SI_SD)
    pdf_si = gamma_pdf(grid, epiestim)
    (line_si,) = ax.plot(
        grid,
        pdf_si,
        color=CORAL,
        linewidth=1.6,
        linestyle="--",
        label=(
            f"EpiEstim serial interval: {EPIESTIM_SI_MEAN:.1f} d, "
            f"SD {EPIESTIM_SI_SD:.1f} d"
        ),
    )

    line_mean = ax.axvline(
        stats["continuous_mean"],
        color=SLATE,
        linewidth=1.0,
        linestyle=":",
        label=f"Mean, {stats['continuous_mean']:.1f} d",
    )

    ax.set_xlabel("Generation interval (days)")
    ax.set_ylabel("Density")
    ax.set_xlim(0.0, x_max)

    # Headroom above the tallest feature, so the upper-right legend never sits
    # on top of the density.
    peak = max(float(density.max()), float(pdf_matched.max()), float(pdf_si.max()))
    ax.set_ylim(0.0, peak * 1.45)

    handles = [bars]
    if line_fit is not None:
        handles.append(line_fit)
    handles += [line_si, line_mean]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper right",
        handlelength=1.7,
        borderaxespad=0.2,
    )
    logger.info("drew the implied generation-interval panel, peak density %.4f", peak)


def draw_rate_artefact(ax, sample, stats: dict[str, float], n_bins: int = 12) -> None:
    """Draw the infectious-period artefact panel on ``ax``.

    Across equal-count strata of the infectious period, plots the relative
    instantaneous transmission rate per case, which is proportional to one over
    the infectious period, against a flat line for the expected number of
    secondary infections, which does not depend on the infectious period.

    Args:
        ax: Matplotlib axes to draw into.
        sample: Monte-Carlo sample from ``sample_generation_intervals``.
        stats: Summary statistics from ``summarise``.
        n_bins: Number of equal-count strata of the infectious period.
    """
    strata = rate_by_infectious_period(sample, n_bins=n_bins)
    d_mid = strata["infectious_period"]
    rel_rate = strata["relative_rate"] / strata["relative_rate"][0]

    ax.plot(
        d_mid,
        rel_rate,
        marker="o",
        markersize=3.5,
        color=CORAL,
        linewidth=1.5,
        label="Instantaneous rate per case, relative",
    )
    ax.axhline(
        1.0,
        color=GREY,
        linewidth=1.2,
        linestyle="--",
        label="Expected secondary infections, relative",
    )
    ax.plot(
        [],
        [],
        linestyle="none",
        label=f"corr(d, generation interval) = {stats['corr_infectious_gi']:.2f}",
    )

    ax.set_xlabel("Infectious period $d$ (days)")
    ax.set_ylabel("Relative to shortest-$d$ stratum")
    ax.set_ylim(0.0, 1.35)
    ax.legend(frameon=False, loc="upper right", handlelength=1.7, borderaxespad=0.2)
    logger.info("drew the infectious-period artefact panel")
