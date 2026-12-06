"""Violin distributions of individual original-scale 95% interval widths."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

from report import OUT, AXES, SIGMAS as STRENGTHS, COLORS


def main(log_ratio=False):
    previous = relocated_json_loads((OUT / "individual_interval_widths_validation.json").read_text())
    source = previous["source"]
    assert hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() == source["sha256"]
    csv_path = OUT / "interval_widths_WIS_all_outbreaks.csv"
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert csv_hash == previous["artifacts"][csv_path.name]
    groups = defaultdict(list)
    with csv_path.open() as f:
        for row in relocated_dict_reader(f):
            lo, hi = float(row["lower95"]), float(row["upper95"])
            width = np.log(hi / lo) if log_ratio else float(row["width95"])
            if log_ratio:
                np.testing.assert_allclose(width, np.log(hi) - np.log(lo), rtol=1e-13)
            else:
                np.testing.assert_allclose(width, hi - lo, rtol=1e-13)
            assert np.isfinite(width) and width > 0
            groups[(row["axis"], float(row["sigma"]), float(row["r_true"]))].append(width)
    assert len(groups) == 91 and sum(map(len, groups.values())) == 18200
    assert all(len(widths) == 200 for widths in groups.values())
    rs = sorted({r for _, _, r in groups})
    fig, axs = plt.subplots(len(rs), len(AXES), figsize=(12.6, 16.8), sharex=True, sharey="row")
    colour = "#286bb0"
    positions = np.arange(len(STRENGTHS)) if log_ratio else np.asarray(STRENGTHS)
    palette = COLORS if log_ratio else [colour] * len(STRENGTHS)
    plotted = 0
    for i, r in enumerate(rs):
        row_max = max(max(widths) for key, widths in groups.items() if key[2] == r)
        for j, (axis, label) in enumerate(AXES):
            ax = axs[i, j]
            data = [np.asarray(groups[("baseline" if s == 0 else axis, s, r)]) for s in STRENGTHS]
            violin = ax.violinplot(data, positions=positions, widths=.65 if log_ratio else .057, points=400,
                                   bw_method="scott", showmeans=False,
                                   showmedians=True, showextrema=False)
            for body, body_colour in zip(violin["bodies"], palette):
                body.set_facecolor(body_colour)
                body.set_edgecolor(body_colour)
                body.set_linewidth(.6)
                body.set_alpha(.35)
            violin["cmedians"].set_color(palette)
            violin["cmedians"].set_linewidth(1)
            # Faint raw observations keep sparse tails and outliers visible on a linear axis.
            for s, position, widths, body_colour in zip(STRENGTHS, positions, data, palette):
                key = f"violin|{'log-ratio' if log_ratio else 'linear'}|{'baseline' if s == 0 else axis}|{s}|{r}"
                seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
                jitter_halfwidth = .10 if log_ratio else .010
                jitter = np.random.default_rng(seed).uniform(-jitter_halfwidth, jitter_halfwidth, len(widths))
                ax.scatter(position + jitter, widths, s=3, color=body_colour, alpha=.12,
                           linewidths=0, zorder=3)
                plotted += len(widths)
            ax.set_ylim(0, row_max * 1.06)
            ax.set_xlim(*((-.5, 3.5) if log_ratio else (-.045, .545)))
            ax.set_xticks(positions, [f"{s:g}" for s in STRENGTHS])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:g}"))
            ax.tick_params(labelsize=9, length=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=".92", lw=.6, zorder=0)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(label, fontsize=12, pad=10)
            if j == 0:
                ax.set_ylabel(rf"$r = {r:g}$", fontsize=11, labelpad=12)
            if i == len(rs) - 1:
                ax.set_xlabel(r"Perturbation strength, $s$", fontsize=10)
            assert ax.get_yscale() == "linear"
            assert all(np.min(w) >= ax.get_ylim()[0] and np.max(w) <= ax.get_ylim()[1] for w in data)
    assert plotted == 22400
    ylabel = (r"95% interval width, $\ln(U_{95}/L_{95})$" if log_ratio
              else r"95% interval width, $U_{95}-L_{95}$ (linear scale)")
    fig.text(.018, .52, ylabel,
             rotation=90, ha="center", va="center", fontsize=12)
    if not log_ratio:
        fig.text(.54, .013, "Each violin: 200 outbreaks; dots: individual widths; bars: medians. Full observed ranges retained.",
                 ha="center", va="center", fontsize=9)
    fig.subplots_adjust(left=.10, right=.99, top=.967, bottom=.055, hspace=.20, wspace=.13)
    artifacts = []
    stem = "figS5_WIS_log_ratio_violin_s" if log_ratio else "figS5_WIS_widths_violin_linear"
    for ext in ("png", "pdf"):
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
        artifacts.append(path)
    plt.close(fig)
    validation = dict(
        source=source, source_sha256_verified=True,
        individual_width_export={"path": str(csv_path), "sha256": csv_hash},
        method="wis_adaptive", unique_outbreaks=18200, unique_conditions=91,
        row_true_r=rs, column_misspecification=[axis for axis, _ in AXES],
        perturbation_strength_symbol="s", perturbation_strength_values=STRENGTHS,
        x_positions=positions.tolist(), equal_categorical_spacing=log_ratio,
        violin_count=112, observations_per_violin=200, displayed_widths=plotted,
        statistic="Individual natural log(U95/L95)" if log_ratio else "Individual original-scale U95-L95, without any log transformation",
        y_axis="Linear, zero-based, shared within each row; retains every observed width",
        kde="Gaussian, Scott bandwidth, evaluated at 400 points between each observed minimum and maximum; no tail trimming",
        violin_colours=palette, violin_alpha=.35, point_alpha=.12,
        median_bars=True, means=False, confidence_bands=False,
        baseline="Same baseline widths repeated in four columns; exported once",
        calibration_refitted=False, overall_title=False, explanatory_footer=not log_ratio,
        all_widths_positive_and_visible=True,
        provenance_limit="Same archived WIS predictions as previous figures; not regenerated with latest Fig. 5 pairings.",
        artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
    )
    validation_name = "violin_log_ratio_s_validation.json" if log_ratio else "violin_widths_linear_validation.json"
    (OUT / validation_name).write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps({"violins": 112, "observations_per_violin": 200,
                      "artifacts": [str(p) for p in artifacts]}, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-ratio", action="store_true",
                        help="Plot natural log(U/L) with coloured s groups at equal x spacing.")
    main(parser.parse_args().log_ratio)
