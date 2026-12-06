"""True versus estimated r: rows are perturbation axes; columns are strengths."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import os

OUT = (PACKAGE_ROOT / 'codes/sensitivity')
ROOT = PACKAGE_ROOT
os.environ.setdefault("MPLCONFIGDIR", str((PACKAGE_ROOT / 'codes/sensitivity/.mplconfig')))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

SOURCE = (PACKAGE_ROOT / 'data/sensitivity/wis_perturbation_repeat/results_all.csv')
AXES = [("size", "Seeding size"), ("split", "Seeding split"),
        ("migrate", "Mobility rate"), ("migstruct", "Mobility structure")]
STRENGTHS = [0., .1, .25, .5]
COLORS = ["#7b8188", "#65a7cd", "#286bb0", "#c44e22"]


def main():
    verified = relocated_json_loads(((PACKAGE_ROOT / 'data/sensitivity/point_accuracy_current_S7_S8/validation.json')).read_text())
    digest = hashlib.sha256((PACKAGE_ROOT / 'data/sensitivity/wis_perturbation_repeat/results_all.csv').read_bytes()).hexdigest()
    assert digest == verified["source_sha256"]
    groups = defaultdict(list)
    for row in relocated_dict_reader((PACKAGE_ROOT / 'data/sensitivity/wis_perturbation_repeat/results_all.csv').open()):
        groups[(row["axis"], float(row["sigma"]))].append(
            (float(row["r_true"]), float(row["r_hat"])))
    assert len(groups) == 13 and all(len(v) == 1400 for v in groups.values())
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.linewidth": .8, "font.size": 10})
    fig, axs = plt.subplots(4, 4, figsize=(12.4, 12.4), sharex=True, sharey=True)
    limits = (.01, 20.)
    displayed = 0
    for i, (axis, label) in enumerate(AXES):
        for j, (s, color) in enumerate(zip(STRENGTHS, COLORS)):
            ax = axs[i, j]
            data = np.asarray(groups[("baseline" if s == 0 else axis, s)])
            x, y = data.T
            assert np.all(np.isfinite(data)) and np.all(data > limits[0]) and np.all(data < limits[1])
            assert len(np.unique(x)) == 7
            ax.plot(limits, limits, color="#444444", linestyle="--", linewidth=.9, zorder=1)
            ax.scatter(x, y, color=color, s=9, alpha=.24, marker="s", linewidths=0,
                       rasterized=True, zorder=2)
            ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which="major", labelsize=9, length=3)
            ax.tick_params(which="minor", length=1.5, color=".6")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(which="major", color=".93", linewidth=.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(rf"$s = {s:g}$", color=color, fontsize=13, pad=11)
            if j == 0:
                ax.set_ylabel(label + "\n" + r"Estimated $r$", fontsize=11, labelpad=8)
            if i == 3:
                ax.set_xlabel(r"True $r$", fontsize=11)
            displayed += len(x)
    assert displayed == 22400
    fig.legend(handles=[Line2D([], [], color="#444444", linestyle="--", linewidth=.9,
                               label=r"Exact recovery ($\hat{r}=r_{\mathrm{true}}$)")],
               loc="lower center", bbox_to_anchor=(.53, .012), frameon=False, fontsize=10)
    fig.subplots_adjust(left=.105, right=.985, top=.955, bottom=.075, hspace=.14, wspace=.12)
    for ext in ("png", "pdf"):
        fig.savefig((PACKAGE_ROOT / 'codes/sensitivity') / f"point_accuracy_true_vs_estimate.{ext}", dpi=210,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    caption = (
        "Point-estimate accuracy under misspecified seeding and mobility. Rows indicate "
        "misspecification type and columns indicate perturbation strength s = 0, 0.1, 0.25 "
        "and 0.5, coloured grey, light blue, blue and orange, respectively. Each square shows "
        "the predictive median r_hat from one simulated outbreak, plotted against the true "
        "dispersion parameter r; 200 outbreaks are shown at each of seven true r values per "
        "panel. The dashed line indicates exact recovery. Both axes are logarithmic and use "
        "identical limits across all panels. No uncertainty intervals, jitter, or subsampling "
        "are used. The same unperturbed baseline is repeated across rows in the first column. "
        "The predictor remained fixed. These predictions belong to the archived predictor "
        "family used for the current SI Figs. S7-S8; they do not evaluate later replacement "
        "Fig. 5a predictors."
    )
    ((PACKAGE_ROOT / 'codes/sensitivity/caption_true_vs_estimate.txt')).write_text(caption + "\n")
    validation = dict(source=str((PACKAGE_ROOT / 'data/sensitivity/wis_perturbation_repeat/results_all.csv')), source_sha256=digest, source_verified=True,
                      unique_outbreaks=18200, displayed_points=displayed, panels=16,
                      outbreaks_per_true_r_per_panel=200, true_r_values=[.025,.06,.1,.3,.6,1.,2.],
                      rows=[x[0] for x in AXES], columns=STRENGTHS, colors=COLORS,
                      axes="log-log, shared identical limits, equal aspect", limits=limits,
                      points="Individual outbreak predictive medians", point_alpha=.24,
                      uncertainty_bars=False, jitter=False, subsampling=False,
                      all_points_within_axes=True,
                      baseline="Same unperturbed baseline repeated across the four rows",
                      source_matches_current_S7_S8_archive=True,
                      predictor_refitted=False, provenance_limit=verified["provenance_limit"])
    ((PACKAGE_ROOT / 'data/sensitivity/point_accuracy_current_S7_S8/validation_true_vs_estimate.json')).write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
