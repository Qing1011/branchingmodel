#!/usr/bin/env python3
"""fig4_plot_original_style.py - render the rebuilt Fig. 4 in the manuscript's panel style.

Reproduces the look of the Fig. 4 embedded in the R2 manuscript: one square sky-blue marker per
scored realisation with its 95 % credible interval as a vertical bar, an orange-red dashed
identity line labelled "True r / R0 = <R0>" in the upper left, the text "Predicted +/- 95%CI" in
the lower right, log-log axes labelled r, no grid, and bold panel letters a, b, c.
Input : results/fig4_R0-<R0>.csv  (from fig4_laplace.py)
Output: results/fig4_R0-<R0>_panel.png|pdf  (single panels, 450 dpi)
        results/fig4_original_style.png|pdf  (three panels with letters, drop-in for the manuscript)
Run with an environment that has matplotlib and pandas (e.g. conda env `atlas`).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = (PACKAGE_ROOT / 'codes/fig4')
RES = Path(os.environ.get("FIG4_RESULTS", (PACKAGE_ROOT / 'data/baseline/results/fig4')))
R0S = ["1.5", "2.5", "5.5"]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("fig4")

BLUE = "#87ceeb"      # skyblue, as in the manuscript panels
ORANGE = "#ff4500"    # orangered
LIM = (0.012, 70)
PANEL_IN = (1.96, 1.84)  # single-panel size in inches at 450 dpi


def draw_panel(ax, r0: str, df: pd.DataFrame) -> None:
    """Draw one manuscript-style panel for a given R0 into ``ax``."""
    x, y = df["true_r"].values, df["r_hat"].values
    yerr = np.vstack([y - df["lo"].values, df["hi"].values - y])
    # markers + bars first (zorder 1) so the identity line sits on top, as in the original
    ax.errorbar(x, y, yerr=yerr, fmt="s", ms=2.0, color=BLUE, ecolor=BLUE, elinewidth=0.6,
                capsize=0, alpha=0.45, zorder=1)
    ax.plot(LIM, LIM, "--", color=ORANGE, lw=1.0, dashes=(4, 2), zorder=3, label=f"True $r$\n$R_0={r0}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LIM); ax.set_ylim(LIM)
    ax.set_xlabel("$r$", fontsize=8); ax.set_ylabel("$r$", fontsize=8)
    ax.tick_params(axis="both", which="major", labelsize=7, width=0.8, length=3)
    ax.tick_params(axis="both", which="minor", width=0.5, length=1.5)
    ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.6)
    ax.text(0.97, 0.06, "Predicted $\\pm$ 95%CI", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def panel(r0: str, df: pd.DataFrame) -> None:
    """Save one panel on its own."""
    fig, ax = plt.subplots(figsize=PANEL_IN, dpi=450)
    draw_panel(ax, r0, df)
    fig.tight_layout(pad=0.3)
    out = str(RES / f"fig4_R0-{r0}_panel")   # str: Path.with_suffix would treat ".5_panel" as a suffix
    fig.savefig(out + ".png", dpi=450); fig.savefig(out + ".pdf")
    plt.close(fig)
    LOG.info("R0=%s: %d realisations, coverage %.3f -> %s.(png|pdf)", r0, len(df), df["covers"].mean(), out)


def compose(dfs: dict) -> None:
    """Three panels side by side with bold letters a, b, c, as embedded in the manuscript."""
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL_IN[0] + 0.9, PANEL_IN[1] + 0.25), dpi=450)
    for ax, r0, letter in zip(axes, R0S, "abc"):
        draw_panel(ax, r0, dfs[r0])
        ax.text(-0.36, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")
    fig.tight_layout(pad=0.3, w_pad=2.2)
    out = RES / "fig4_original_style"
    fig.savefig(out.with_suffix(".png"), dpi=450); fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    LOG.info("wrote %s.(png|pdf)", out)


def main():
    dfs = {}
    for r0 in R0S:
        csv = RES / f"fig4_R0-{r0}.csv"
        if csv.exists():
            dfs[r0] = pd.read_csv(csv)
            panel(r0, dfs[r0])
        else:
            LOG.warning("missing results for R0=%s", r0)
    if len(dfs) == 3:
        compose(dfs)


if __name__ == "__main__":
    main()
