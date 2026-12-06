"""Create a separate WIS calibration display omitting only the r=20 condition."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import csv
import hashlib
from pathlib import Path

from io_utils import write_bytes, write_json
from plot import OUT, R_VALUES, plot


STEM = 'fig4_calibration_wis120_test200_excluding_r20'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = OUT / 'results/test_coverage.csv'
    preserve = [source, OUT / 'results/test_summary.csv', OUT / 'results/test_predictions.csv',
                OUT / 'results/calibration_freeze.json',
                OUT / 'results/fig4_calibration_wis120_test200.png',
                OUT / 'results/fig4_calibration_wis120_test200.pdf']
    before = {str(p.relative_to(OUT)): digest(p) for p in preserve}
    with source.open() as handle:
        rows = list(relocated_dict_reader(handle))
    for row in rows:
        for key in row:
            if key != 'method':
                row[key] = float(row[key])
    values = tuple(r for r in R_VALUES if r != 20.)
    assert len(values) == 20 and 20. not in values
    displayed = [row for row in rows if row['method'] == 'wis120' and row['true_r'] in values]
    assert len(displayed) == 3 * 20 * 11
    assert all(row['n'] == 200 for row in displayed)
    for r0 in (1.5, 2.5, 5.5):
        for r in values:
            group = [row for row in displayed if row['R0'] == r0 and row['true_r'] == r]
            assert len(group) == 11
            assert len({row['nominal_coverage'] for row in group}) == 11
    outputs = plot(rows, ['wis120'], STEM, r_values=values)
    assert before == {str(p.relative_to(OUT)): digest(p) for p in preserve}
    caption = (
        'Fig. Sx | Empirical coverage of WIS-calibrated predictive intervals for the fixed-R0 synthetic benchmark. '
        'Panels a–c correspond to R0 = 1.5, 2.5 and 5.5, respectively. Each colored curve represents '
        'one true dispersion parameter r, with colors identified by the shared color scale. '
        'Empirical coverage was calculated from 200 independent test outbreaks per (r, R0) combination '
        'at nominal interval levels of 10%, 20%, ..., 90%, 95% and 99%. The gray dashed diagonal indicates '
        'equality between nominal and empirical coverage. Uncertainty calibration used 120 held-out '
        'outbreaks per combination, with the encoder and predictive means fixed. The display includes '
        '20 r values from 0.025 to 13.333; the r = 20 condition is omitted from this display only. '
        'The original full-range results are retained separately.\n'
    )
    write_bytes(OUT / f'results/{STEM}_caption.txt', caption.encode())
    write_json(OUT / f'results/{STEM}_provenance.json', dict(
        method='wis120', excluded_r=[20.], displayed_r=list(values),
        n_test_per_condition=200, n_calibration_per_condition=120,
        nominal_levels=[.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99],
        display_only_change=True, refitting=False,
        colors='Original colors retained for each remaining r; colorbar has 20 entries',
        source_and_preserved_files_sha256=before,
        plot_code_sha256=digest((PACKAGE_ROOT / 'codes/fig4/plot_fig4_calibration_excluding_r20.py').with_name('plot.py')),
        adapter_code_sha256=digest((PACKAGE_ROOT / 'codes/fig4/plot_fig4_calibration_excluding_r20.py')),
        outputs={p.name: digest(p) for p in outputs},
    ))
    print('\n'.join(str(p) for p in outputs))


if __name__ == '__main__':
    main()
