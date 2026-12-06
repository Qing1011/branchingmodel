"""Build the implied generation-interval figure as a single standalone panel.

Same content as panel (a) of the two-panel figure from ``make_gi_figure.py``,
drawn on its own for use as a one-panel Supplementary figure. All labels sit in
the legend so none of them overlaps the plotted density, and the figure makes no
reference to the day-rounding of infection times.

Outputs, written under ``results/`` unless ``--out-dir`` says otherwise:

* ``fig_implied_gi_panel_a.png`` / ``.pdf``

Usage:
    python make_gi_panel_a.py
    python make_gi_panel_a.py --n-draws 5000000 --out-dir /tmp/gi
"""

from __future__ import annotations
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader


import argparse
import logging
from pathlib import Path

from gi_model import analytic_moments, sample_generation_intervals, summarise
from gi_plot import RC_PARAMS, draw_implied_gi

logger = logging.getLogger("make_gi_panel_a")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-draws",
        type=int,
        default=2_000_000,
        help="Monte-Carlo sample size (default: 2000000).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=(PACKAGE_ROOT / 'codes/generation_interval/results'),
        help="Directory for the figure (default: ./results).",
    )
    parser.add_argument(
        "--seed", type=int, default=20260909, help="Random seed (default: 20260909)."
    )
    parser.add_argument(
        "--x-max",
        type=float,
        default=18.0,
        help="Upper limit of the horizontal axis in days (default: 18).",
    )
    parser.add_argument(
        "--show-gamma-fit",
        action="store_true",
        help=(
            "Also draw the Gamma density matched to the implied distribution's own "
            "moments. Off by default: the histogram already is that distribution, so "
            "the curve adds no evidence and sits almost on top of the EpiEstim density."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Draw and save the standalone implied generation-interval figure."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args()

    sample = sample_generation_intervals(args.n_draws, seed=args.seed)
    stats = summarise(sample)
    analytic = analytic_moments()
    logger.info(
        "closed form: mean %.3f d, SD %.3f d", analytic["mean"], analytic["sd"]
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC_PARAMS)

    fig, ax = plt.subplots(figsize=(4.9, 3.3))
    draw_implied_gi(ax, sample, stats, x_max=args.x_max, show_gamma_fit=args.show_gamma_fit)
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        path = args.out_dir / f"fig_implied_gi_panel_a{suffix}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        logger.info("wrote %s", path)
    plt.close(fig)

    print(
        f"\nimplied generation interval: mean {stats['continuous_mean']:.2f} d, "
        f"SD {stats['continuous_sd']:.2f} d, median {stats['continuous_median']:.2f} d"
    )


if __name__ == "__main__":
    main()
