#!/usr/bin/env python3
"""Report SI WIS results, distinguishing fresh head fits from the main reference."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import csv
import json
from pathlib import Path
import sys

import numpy as np
import si_config as S
sys.path.insert(0, str(S.TR))
import joint_wis as W

BASE = S.BASE / 'fresh_head_refit_20261202'


def c95(metrics):
    return next(row for row in metrics['levels'] if np.isclose(row['nominal'], .95))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs, estimates, metrics, curves, conditional = [], [], [], [], []
    for arm in S.JOBS.values():
        run = S.PRIMARY if arm['primary'] else BASE / 'arms' / str(arm['job'])
        validation = run / ('final_validation.json' if arm['primary'] else 'validation.json')
        if not validation.exists():
            raise FileNotFoundError(f'Incomplete arm {arm["job"]}: {validation}')
        hist_path = S.BASE / 'sources/results' / f"eval2p_{arm['tag']}.json"
        hist = relocated_json_loads(hist_path.read_text())['real']
        real_path = run / 'real/empirical_wis_real.json'
        real = relocated_json_loads(real_path.read_text())['real']
        test_path = run / 'evaluation/empirical_wis_test_independent_test.json'
        test = relocated_json_loads(test_path.read_text())
        assert test['means_unchanged'] and test['independent_test'] and test['n_test'] == 2000
        status = 'main_existing_predictor' if arm['primary'] else 'fresh_head_refit'
        common = dict(job=arm['job'], seeds=arm['seeds'], alpha_pre=arm['alpha_pre'],
                      alpha_post=arm['alpha_post'], head_origin=status)
        estimate = dict(common, p_post_gt_pre=real['p_post_gt_pre'], prior_probability=real['p_post_gt_pre_prior'],
                        ood_ratio=real['ood_ratio'], source=str(real_path))
        for key in ('r_pre', 'r_post', 'ratio'):
            estimate.update({key: real[key]['median'], key + '_lo_raw': real[key]['ci'][0],
                             key + '_hi_raw': real[key]['ci'][1], key + '_historical': hist[key]['median'],
                             key + '_change_due_to_head_fit': real[key]['median'] / hist[key]['median'] - 1})
        estimates.append(estimate)
        for method in ('temperature', 'wis'):
            for key in W.NAMES:
                overall = test[method]['overall'][key]
                level = c95(overall)
                metrics.append(dict(common, method=method, quantity=key, wis=overall['wis'],
                                    coverage95=level['coverage'], coverage95_lo=level['wilson95'][0],
                                    coverage95_hi=level['wilson95'][1], width95_log=level['mean_width_log']))
                for level in overall['levels']:
                    curves.append(dict(common, method=method, quantity=key, **level))
            for key in W.NAMES[:2]:
                for row in test[method]['by_parameter'][key]:
                    m = row['metrics'][key]
                    level = c95(m)
                    conditional.append(dict(common, method=method, quantity=key,
                        true_r=float(np.exp(row['true_log_value'])), n=m['n'], coverage95=level['coverage'],
                        coverage95_lo=level['wilson95'][0], coverage95_hi=level['wilson95'][1], wis=m['wis']))
        runs.append((arm, test, run))
    for name, rows in [('table_s3_wis_fresh_heads.csv', estimates), ('calibration_metrics.csv', metrics),
                       ('coverage_curves.csv', curves), ('conditional_coverage95.csv', conditional)]:
        with (BASE / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    W.write_json(BASE / 'summary.json', dict(completed=True, n_sensitivity_heads_refitted=5,
        main_predictor_preserved=True, original_encoders_unchanged=True,
        n_fitting_per_seeding_setting=6300, n_calibration_per_arm=2000, n_test_per_arm=2000,
        estimates=estimates, metrics=metrics,
        limits=['SI heads were fitted afresh because their original fitted heads and fitting data were unavailable.',
                'Changes to medians relative to historical SI results reflect head refitting; WIS holds the new means fixed.',
                'Temperature and WIS are compared on identical new predictors and test outbreaks within each arm.',
                'The main row reuses the separately verified manuscript-model WIS analysis with its existing reconstructed head.',
                'Narrow-prior historical replay supports the sensitivity DGP settings; direct replay of missing wide-prior archives is unavailable.',
                'Pooled calibration does not establish conditional or full joint calibration.'],
        sources=[dict(job=arm['job'], run=str(run), test_sha256=W.sha256(run / 'evaluation/empirical_wis_test_independent_test.json'),
                      real_sha256=W.sha256(run / 'real/empirical_wis_real.json')) for arm, _, run in runs]))
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#0072B2', '#D55E00', '#009E73']
    labels = ['Pre', 'Post', 'Post/pre ratio']
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True, layout='constrained')
    for ax, (arm, test, _) in zip(axes.flat, runs):
        ax.plot([0, 1], [0, 1], color='.6', lw=1)
        for key, color, label in zip(W.NAMES, colors, labels):
            for method, style in [('temperature', '--'), ('wis', '-')]:
                rows = test[method]['overall'][key]['levels']
                ax.plot([r['nominal'] for r in rows], [r['coverage'] for r in rows], style,
                        color=color, lw=1.5, label=label if method == 'wis' else None)
        suffix = 'main reference' if arm['primary'] else 'fresh head'
        ax.set(title=f"Seeds {arm['seeds']:,}; ascertainment {arm['alpha_pre']:g}/{arm['alpha_post']:g}\n{suffix}",
               xlim=(0, 1), ylim=(0, 1))
    for ax in axes[1]: ax.set_xlabel('Nominal central coverage')
    for ax in axes[:, 0]: ax.set_ylabel('Independent-test coverage')
    axes[0, 0].legend(frameon=False, loc='upper left')
    fig.supxlabel('Solid: WIS; dashed: temperature. Same predictor and test data within each panel.', fontsize=9)
    for ext in ('png', 'pdf'): fig.savefig(BASE / f'si_coverage_curves.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True, layout='constrained')
    for ax, (arm, test, _) in zip(axes.flat, runs):
        ax.axhline(.95, color='.5', ls=':', lw=1)
        for key, color, label in zip(W.NAMES[:2], colors, labels):
            for method, style in [('temperature', '--'), ('wis', '-')]:
                rows = test[method]['by_parameter'][key]
                ax.plot([np.exp(r['true_log_value']) for r in rows],
                        [c95(r['metrics'][key])['coverage'] for r in rows], style,
                        color=color, marker='o' if method == 'wis' else None, ms=3,
                        label=label if method == 'wis' else None)
        ax.set(xscale='log', ylim=(0, 1.02), title=f"Seeds {arm['seeds']:,}; {arm['alpha_pre']:g}/{arm['alpha_post']:g}")
    for ax in axes[1]: ax.set_xlabel('True dispersion parameter')
    for ax in axes[:, 0]: ax.set_ylabel('Coverage of central 95% intervals')
    axes[0, 0].legend(frameon=False)
    fig.supxlabel('Solid: WIS; dashed: temperature. 200 test outbreaks per marginal parameter value.', fontsize=9)
    for ext in ('png', 'pdf'): fig.savefig(BASE / f'si_conditional_coverage95.{ext}', dpi=180)
    plt.close(fig)
    print(json.dumps(dict(completed=True, output=str(BASE), n_arms=len(runs)), indent=2))


if __name__ == '__main__':
    main()
