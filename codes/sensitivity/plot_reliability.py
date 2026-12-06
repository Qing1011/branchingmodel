"""Reliability diagrams from saved, temperature-scaled post-hoc predictions.

Recover each prediction's log-scale SD from its saved 95% bounds, then
evaluate central Gaussian intervals at other nominal levels using the same SD.
No new model fitting, simulation, or level-specific calibration is performed.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from statistics import NormalDist
from collections import defaultdict
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = (PACKAGE_ROOT / 'codes/sensitivity')
SOURCE = (PACKAGE_ROOT / 'data/sensitivity/historical_reference_predictions.csv')
LEVELS = np.array([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
NORMAL = NormalDist()
Z95 = NORMAL.inv_cdf(0.975)
ZS = np.array([NORMAL.inv_cdf((1 + q) / 2) for q in LEVELS])
AXES = [("size", "Seeding size"), ("split", "Seeding split"),
        ("migrate", "Mobility rate"), ("migstruct", "Mobility structure")]
AXIS_COLORS = {"size": "#c44e22", "split": "#9565a4",
               "migrate": "#2875a7", "migstruct": "#23896a"}
SIGMA_COLORS = {0.1: "#64a5cd", 0.25: "#286bb0", 0.5: "#c44e22"}
BASE_COLOR = "#c9a431"
GROUPS = defaultdict(list)

with (PACKAGE_ROOT / 'data/sensitivity/historical_reference_predictions.csv').open() as handle:
    rows = list(relocated_dict_reader(handle))
for row in rows:
    for key in ("r_true", "sigma", "mu", "lo", "hi", "var", "noise"):
        row[key] = float(row[key])
    row["log_sd"] = (np.log(row["hi"]) - np.log(row["lo"])) / (2 * Z95)
    assert np.isclose((np.log(row["lo"]) + np.log(row["hi"])) / 2, row["mu"])
    GROUPS[(row["axis"], row["sigma"], row["r_true"])].append(row)
RS = sorted({key[2] for key in GROUPS})
METRICS = {}
table = []
for (axis, sigma, r), sub in sorted(GROUPS.items()):
    assert len(sub) == 200
    mu = np.array([x["mu"] for x in sub])
    sd = np.array([x["log_sd"] for x in sub])
    inside = np.abs(np.log(r) - mu[:, None]) <= sd[:, None] * ZS[None, :]
    coverage = inside.mean(axis=0)
    assert np.array_equal(inside[:, list(LEVELS).index(0.95)],
                          np.array([bool(int(x["cover"])) for x in sub]))
    METRICS[(axis, sigma, r)] = coverage
    for j, nominal in enumerate(LEVELS):
        zsd = ZS[j] * sd
        width = np.exp(mu + zsd) - np.exp(mu - zsd)
        table.append(dict(axis=axis, sigma=sigma, r_true=r, n=len(sub),
                          nominal_level=nominal, observed_coverage=coverage[j],
                          mean_interval_width=float(width.mean()),
                          median_interval_width=float(np.median(width)),
                          mean_log_interval_width=float((2 * zsd).mean())))
with ((PACKAGE_ROOT / 'data/sensitivity/sensitivity_reliability/reliability_metrics.csv')).open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)


def draw(series, filename, subtitle):
    fig, axs = plt.subplots(2, 4, figsize=(12.6, 6.6))
    for i, r in enumerate(RS):
        ax = axs.flat[i]
        ax.plot([0, 1], [0, 1], "--", color="#42566c", lw=1.6, dashes=(5, 4))
        for axis, sigma, label, color in series:
            observed = METRICS[(axis, sigma, r)]
            ax.plot(LEVELS, observed, "-o", color=color, lw=1.4, ms=4,
                    markerfacecolor="none", markeredgewidth=1,
                    alpha=0.92, zorder=3 if axis == "baseline" else 2)
        ax.set(xlim=(0, 1.015), ylim=(0, 1.025), title=f"True r = {r:g}")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, .25, .5, .75, 1], labels=["0", ".25", ".5", ".75", "1"])
        ax.set_yticks([0, .25, .5, .75, 1], labels=["0", ".25", ".5", ".75", "1"])
        ax.set_xlabel("Nominal interval level", fontsize=10)
        ax.set_ylabel("Observed coverage", fontsize=10)
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#a8adb4")
        ax.grid(color="#eceef1", lw=0.5)
    legend_ax = axs.flat[7]
    legend_ax.axis("off")
    handles = [Line2D([], [], color="#42566c", ls="--", lw=1.7, label="Ideal calibration (y = x)")]
    handles += [Line2D([], [], color=color, marker="o", mfc="none", ms=5,
                       lw=1.5, label=label) for _, _, label, color in series]
    legend_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=9.5)
    legend_ax.text(.04, .07, "200 simulations per condition\nCentral intervals: 10–99%",
                   transform=legend_ax.transAxes, fontsize=9, color="#525a65")
    fig.suptitle("Reliability of post-hoc uncertainty intervals", fontsize=15, y=.987)
    fig.text(.5, .939, subtitle, ha="center", fontsize=10.5, color="#515966")
    fig.subplots_adjust(left=.065, right=.987, top=.865, bottom=.09,
                        hspace=.44, wspace=.38)
    for ext in ("png", "pdf"):
        target = (PACKAGE_ROOT / 'codes/sensitivity') / f"{filename}.{ext}"
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
        print(target)
    plt.close(fig)


def draw_grid():
    """Rows are perturbation types; columns are true r; curves are sigma."""
    fig, axs = plt.subplots(4, len(RS), figsize=(18.6, 11.4),
                            sharex=True, sharey=True)
    for row_i, (axis, title) in enumerate(AXES):
        for col_i, r in enumerate(RS):
            ax = axs[row_i, col_i]
            ax.plot([0, 1], [0, 1], "--", color="#42566c", lw=1.2, dashes=(5, 4))
            for sigma in (0., .1, .25, .5):
                key = ("baseline", 0., r) if sigma == 0 else (axis, sigma, r)
                color = BASE_COLOR if sigma == 0 else SIGMA_COLORS[sigma]
                ax.plot(LEVELS, METRICS[key], "-o", color=color, lw=1.25,
                        ms=3.4, markerfacecolor="none", markeredgewidth=.9,
                        alpha=.95)
            ax.set(xlim=(0, 1.015), ylim=(0, 1.025))
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([0, .5, 1], labels=["0", "0.5", "1"])
            ax.set_yticks([0, .5, 1], labels=["0", "0.5", "1"])
            ax.tick_params(labelsize=9)
            ax.grid(color="#eceef1", lw=.55)
            for spine in ax.spines.values():
                spine.set_color("#a8adb4")
            if row_i == 0:
                ax.set_title(f"True r = {r:g}", fontsize=12, pad=10)
    fig.subplots_adjust(left=.09, right=.988, bottom=.12, top=.865,
                        hspace=.25, wspace=.18)
    for row_i, (_, title) in enumerate(AXES):
        pos = axs[row_i, 0].get_position()
        fig.text(.052, (pos.y0 + pos.y1) / 2, title, rotation=90,
                 ha="center", va="center", fontsize=12, fontweight="medium")
    handles = [Line2D([], [], color="#42566c", ls="--", lw=1.5,
                      label="Ideal calibration (y = x)")]
    handles += [Line2D([], [], color=BASE_COLOR if sigma == 0 else SIGMA_COLORS[sigma],
                       marker="o", mfc="none", ms=4.5, lw=1.5,
                       label="σ = 0 (baseline)" if sigma == 0 else f"σ = {sigma:g}")
                for sigma in (0., .1, .25, .5)]
    fig.suptitle("Reliability by perturbation type and true r", fontsize=17, y=.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .951),
               ncol=5, frameon=False, fontsize=11, columnspacing=2.2)
    fig.text(.54, .065, "Nominal interval level", ha="center", fontsize=13)
    fig.text(.015, .49, "Observed coverage", rotation=90, va="center", fontsize=13)
    fig.text(.54, .025, "200 simulations per condition · Central intervals: 10%, 25%, 50%, 75%, 90%, 95%, 99%",
             ha="center", fontsize=10, color="#515966")
    for ext in ("png", "pdf"):
        target = (PACKAGE_ROOT / 'codes/sensitivity') / f"reliability_perturbation_by_true_r.{ext}"
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    draw_grid()
    base = ("baseline", 0., "Baseline (no perturbation)", BASE_COLOR)
    for sigma in (.1, .5):
        draw([base] + [(a, sigma, f"{title} (σ = {sigma:g})", AXIS_COLORS[a])
                       for a, title in AXES],
             f"reliability_sigma{sigma:g}",
             f"Baseline versus each perturbation at σ = {sigma:g}; same fitted model within each r")
    for axis, title in AXES:
        draw([base] + [(axis, s, f"σ = {s:g}", SIGMA_COLORS[s]) for s in (.1, .25, .5)],
             f"reliability_{axis}", f"{title}: baseline versus σ = 0.1, 0.25, and 0.5")
    print("Validated all 18,200 saved 95% intervals; exported", len(table), "metric rows.")
    print("Baseline coverage at nominal 25%, 50%, 75%, 95%:")
    for r in RS:
        c = METRICS[("baseline", 0., r)]
        print(r, [round(float(c[list(LEVELS).index(q)]), 3) for q in (.25, .5, .75, .95)])
