"""Independent checks on test coverage tables, scoring and frozen artifacts."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import hashlib
import json
from statistics import NormalDist
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from io_utils import write_json

OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
PROJECT = PACKAGE_ROOT


def main():
    prediction = pd.read_csv((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_predictions.csv'))
    coverage = pd.read_csv((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_coverage.csv'))
    assert len(prediction) == 37800 and len(coverage) == 2079
    group_keys = ['method', 'R0', 'true_r']
    assert prediction.groupby(group_keys).size().eq(200).all()
    assert prediction.groupby(group_keys)['realization'].nunique().eq(200).all()
    assert prediction.groupby(['R0','true_r','realization'])['mu'].nunique().eq(1).all()
    maximum_wilson_difference = 0
    for _, row in coverage.iterrows():
        group = prediction[(prediction['method'] == row['method']) & (prediction['R0'] == row['R0']) & (prediction['true_r'] == row['true_r'])]
        z = NormalDist().inv_cdf((1 + row['nominal_coverage']) / 2)
        covered = int((abs(np.log(group['true_r'])-group['mu']) <= z*group['sd']).sum())
        assert covered == row['covered'] and abs(covered/200-row['empirical_coverage']) < 1e-14
        ci = binomtest(covered, 200).proportion_ci(method='wilson')
        error = max(abs(ci.low-row['wilson95_lower']),abs(ci.high-row['wilson95_upper']))
        maximum_wilson_difference = max(maximum_wilson_difference,error)
        assert error < 1e-12
    freeze_path = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_freeze.json')
    freeze = relocated_json_loads(freeze_path.read_text())
    assert all(hashlib.sha256(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / name).read_bytes()).hexdigest() == digest for name,digest in freeze['files'].items())
    evaluation = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_evaluation.json')).read_text())
    assert hashlib.sha256(freeze_path.read_bytes()).hexdigest() == evaluation['calibration_freeze_sha256']
    development = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_development.json')).read_text())
    for record in development['results'].values():
        assert record['n_calibration'] == 2520
        assert record['chosen'] == min(record['cross_validation'],key=lambda x:record['cross_validation'][x]['mean_validation_wis'])
        assert all(f['n_fit'] == 2016 and f['n_validation'] == 504
                   for candidate in record['cross_validation'].values() for f in candidate['folds'])
    assert not subprocess.check_output(['git','-C',str((PACKAGE_ROOT / 'data/baseline')),'status','--porcelain'],text=True).strip()
    report = dict(test_outbreaks=12600, methods=3, outbreaks_per_condition=200,
                  coverage_counts_independently_recomputed=2079,
                  all_wilson_intervals_match_scipy=True, maximum_wilson_difference=maximum_wilson_difference,
                  identical_prediction_means_across_methods=True, calibration_artifacts_unchanged_since_freeze=True,
                  cross_validation_uses_only_existing_120=True, baseline_git_status='clean', all_passed=True)
    write_json((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/final_numeric_validation.json'),report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
