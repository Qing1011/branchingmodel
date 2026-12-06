#!/usr/bin/env python3
"""Render WIS test predictions with the unchanged original manuscript Fig. 4 renderer.

Run with the atlas plotting environment. No model fitting or simulation is performed.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from io_utils import write_bytes, write_json


EXPERIMENT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
WORKSPACE = PACKAGE_ROOT
RESULTS = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results')
SOURCE = (PACKAGE_ROOT / 'codes/fig4/fig4_plot_original_style.py')
PREDICTIONS = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_predictions.csv')
SUMMARY = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_summary.csv')
FREEZE = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_freeze.json')
STEM = "fig4_wis120_test200_original_style"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--display-per-condition", type=int, default=200,
                        help="Randomly display this many of the 200 test outbreaks per (r, R0).")
    parser.add_argument("--seed", type=int, default=20261122,
                        help="Seed for display sampling only; never used for evaluation.")
    args = parser.parse_args()
    if not 1 <= args.display_per_condition <= 200:
        parser.error("--display-per-condition must be between 1 and 200")
    subsample = args.display_per_condition < 200
    stem = (f"fig4_wis120_test200_display{args.display_per_condition}_original_style"
            if subsample else STEM)
    panel_prefix = (f"fig4_wis120_test200_display{args.display_per_condition}"
                    if subsample else "fig4_wis120_test200")
    tracked = [(PACKAGE_ROOT / 'codes/fig4/plot_fig4_wis_original_style.py'), (PACKAGE_ROOT / 'codes/fig4/fig4_plot_original_style.py'), (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_predictions.csv'), (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_summary.csv'), (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_freeze.json')]
    tracked += sorted(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibrators')).glob("wis_R0-*"))
    before = {str(p.relative_to(PACKAGE_ROOT)): sha256(p) for p in tracked}

    spec = importlib.util.spec_from_file_location("fig4_original_renderer", (PACKAGE_ROOT / 'codes/fig4/fig4_plot_original_style.py'))
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    predictions = pd.read_csv((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_predictions.csv'))
    wis = predictions.loc[predictions.method == "wis120"].copy()
    assert len(wis) == 12600
    assert not wis.duplicated(["R0", "true_r", "realization"]).any()
    counts = wis.groupby(["R0", "true_r"]).size()
    assert len(counts) == 63 and (counts == 200).all()
    assert np.isfinite(wis[["mu", "sd", "r_hat", "lo95", "hi95"]]).all().all()
    assert (wis.lo95 > 0).all() and (wis.lo95 <= wis.r_hat).all()
    assert (wis.r_hat <= wis.hi95).all()
    np.testing.assert_allclose(wis.r_hat, np.exp(wis.mu), rtol=1e-12)
    expected_coverage = ((wis.true_r >= wis.lo95) & (wis.true_r <= wis.hi95))
    np.testing.assert_array_equal(wis.covers95.astype(bool), expected_coverage)
    reference = predictions.loc[predictions.method == "original_temperature60"]
    paired = wis.merge(reference, on=["R0", "true_r", "realization"],
                       suffixes=("_wis", "_original"), validate="one_to_one")
    np.testing.assert_array_equal(paired.mu_wis, paired.mu_original)
    np.testing.assert_array_equal(paired.r_hat_wis, paired.r_hat_original)

    summaries = pd.read_csv((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_summary.csv'))
    dfs = {}
    checks = []
    selection = []
    rng = np.random.default_rng(args.seed)
    for r0 in renderer.R0S:
        frame = wis.loc[wis.R0 == float(r0)].sort_values(["true_r", "realization"])
        expected = summaries.loc[(summaries.method == "wis120") &
                                 (summaries.R0 == float(r0))].iloc[0]
        assert len(frame) == 4200
        assert abs(frame.covers95.mean() - expected.coverage95) < 1e-12
        if subsample:
            groups = []
            for _, group in frame.groupby("true_r", sort=True):
                indices = rng.choice(len(group), size=args.display_per_condition, replace=False)
                groups.append(group.iloc[np.sort(indices)])
            displayed = pd.concat(groups).sort_values(["true_r", "realization"])
        else:
            displayed = frame
        assert len(displayed) == 21 * args.display_per_condition
        assert (displayed.groupby("true_r").size() == args.display_per_condition).all()
        assert not displayed.duplicated(["R0", "true_r", "realization"]).any()
        selection.append(displayed[["R0", "true_r", "realization"]])
        dfs[r0] = displayed.rename(columns={"lo95": "lo", "hi95": "hi", "covers95": "covers"})
        checks.append(dict(R0=float(r0), n=len(frame), n_per_r=200,
                           coverage95=float(frame.covers95.mean()),
                           n_displayed=len(displayed), n_displayed_per_r=args.display_per_condition,
                           displayed_intervals_below_plot_limit=int((displayed.lo95 < renderer.LIM[0]).sum()),
                           displayed_intervals_above_plot_limit=int((displayed.hi95 > renderer.LIM[1]).sum())))

    files = []
    # Render outside the synced folder, then replace each completed output atomically.
    with tempfile.TemporaryDirectory(prefix="fig4-wis-original-") as temporary:
        renderer.RES = Path(temporary)
        for r0 in renderer.R0S:
            renderer.panel(r0, dfs[r0])
        renderer.compose(dfs)
        stems = [("fig4_original_style", stem)]
        stems += [(f"fig4_R0-{r0}_panel", f"{panel_prefix}_R0-{r0}_panel")
                  for r0 in renderer.R0S]
        for original, target in stems:
            for extension in ("png", "pdf"):
                output = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results') / f"{target}.{extension}"
                write_bytes(output, (Path(temporary) / f"{original}.{extension}").read_bytes())
                files.append(dict(path=str(output.relative_to((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200'))), sha256=sha256(output)))

    if subsample:
        selected = pd.concat(selection, ignore_index=True)
        assert len(selected) == 63 * args.display_per_condition
        selected_path = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results') / f"{stem}_selection.csv"
        buffer = io.StringIO()
        selected.to_csv(buffer, index=False)
        write_bytes(selected_path, buffer.getvalue().encode())
        files.append(dict(path=str(selected_path.relative_to((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200'))), sha256=sha256(selected_path)))

    after = {str(p.relative_to(PACKAGE_ROOT)): sha256(p) for p in tracked}
    assert before == after, "An input changed while plotting"
    report = dict(
        renderer="Original draw_panel, panel and compose functions imported without modification",
        method="wis120", calibration_outbreaks_per_condition=120,
        test_outbreaks_per_condition=200, total_test_outbreaks=12600,
        displayed_outbreaks_per_condition=args.display_per_condition,
        display_selection=(dict(method="Uniform sampling without replacement within each (R0, true_r) group; no selection on predictions or coverage",
                                seed=args.seed, rng="numpy.default_rng/PCG64")
                           if subsample else "All 200 test outbreaks per condition"),
        evaluation="Coverage and test summary use all 200 test outbreaks per condition",
        axes_limits=list(renderer.LIM),
        interval_note="95% WIS-calibrated predictive intervals; clipped visually at original axes limits only",
        point_estimates_unchanged=True, input_sha256=before, checks=checks, outputs=files,
    )
    write_json((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results') / f"{stem}_provenance.json", report)
    display_description = (
        f"{args.display_per_condition} randomly selected test outbreaks per (r, R0) combination "
        f"from the 200 available (sampling without replacement; visualization seed {args.seed})"
        if subsample else "200 independent test outbreaks at each (r, R0) combination"
    )
    caption = (
        "Fig. 4 | Inference of transmission heterogeneity using the BLL-GNN with WIS-calibrated uncertainty. "
        "Panels a–c correspond to R0 = 1.5, 2.5 and 5.5, respectively. Sky-blue squares show the "
        f"predictive median of r for {display_description}, covering 21 true r values "
        "(0.025–20); vertical bars show 95% WIS-calibrated predictive intervals. All reported coverage "
        "and performance statistics use the full 200 test outbreaks per combination. The orange dashed "
        "line indicates equality between true and inferred r. Both axes are logarithmic. The encoder "
        "and Bayesian output layer were fitted using 180 outbreaks per condition; uncertainty calibration "
        "used a separate development pool of 120 outbreaks per condition, which also included the "
        "60 outbreaks previously used for encoder checkpoint selection. The 200 test outbreaks per "
        "condition were independent of this development pool. Intervals extending beyond the original "
        "axis limits are clipped for display.\n"
    )
    write_bytes((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results') / f"{stem}_caption.txt", caption.encode())
    print(json.dumps(dict(figure=str((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results') / f"{stem}.png"), checks=checks), indent=2))


if __name__ == "__main__":
    main()
