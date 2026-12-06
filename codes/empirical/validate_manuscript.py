#!/usr/bin/env python3
"""Audit the completed manuscript WIS run without refitting or selecting on test data."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=PACKAGE_ROOT
sys.path.insert(0,str((PACKAGE_ROOT / 'codes/empirical')))
import joint_wis as W


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();run=args.run.resolve()
    read=lambda p:relocated_json_loads((run/p).read_text())
    head=read('head/frozen_head.json');freeze=read('calibration_freeze.json')
    check=read('manuscript_predictor_check.json');test=read('evaluation/empirical_wis_test_independent_test.json')
    phases=read('phases/pipeline_completed.json')
    assert check['passed'] and head['config']['r_prior']['r_hi']==20
    assert W.sha256(run/'head/frozen_head.json')==freeze['head_sha256']==check['head_sha256']
    assert W.sha256(run/'calibrator.json')==freeze['calibrator_sha256']==test['calibrator_sha256']==phases['calibrator_sha256']
    assert freeze['recorded_before_independent_test_prediction']
    assert test['independent_test'] and test['means_unchanged']
    cal=W.load_calibrator(run/'calibrator.json')
    cb=W.load_bundle(run/'calibration/calibration.npz');tb=W.load_bundle(run/'evaluation/test.npz')
    rb=W.load_bundle(run/'real/real.npz');reference=W.load_bundle(run/'head/real_reference.npz')
    for b in (cb,tb,rb):
        m,c=W.predict(cal,b['features'],b['mu'],b['epistemic_cov'])
        assert np.array_equal(m,b['mu'])
        W.validate_covariance(c)
        W.validate_covariance(c-b['epistemic_cov'])
    np.testing.assert_array_equal(rb['mu'],reference['mu'])
    W.require_disjoint(cb['groups'],tb['groups'],'calibration/test overlap')
    for b in (cb,tb):W.require_disjoint(b['groups'],head['training_outbreak_ids'],'training overlap')
    assert len(cb['y'])==len(tb['y'])==2000
    seeds=read('observation_seed_allocation.json')
    assert len({seeds[k] for k in ('training','calibration','independent_test')})==3
    assert cb['provenance']['simulation_record']['observation_seed']==seeds['calibration']
    assert tb['provenance']['simulation_record']['observation_seed']==seeds['independent_test']
    assert read('real/empirical_wis_real.json')['real']['wis_test_report_sha256']==W.sha256(run/'evaluation/empirical_wis_test_independent_test.json')
    manifest=read('simulation_manifest.json')
    for role in ('calibration','test'):
        current=manifest['datasets'][role];original=manifest['datasets']['training']
        assert current['simulation_contract']==original['simulation_contract']
        W.require_disjoint(current['simulation_seeds'],original['simulation_seeds'],'historical seed overlap')
    W.require_disjoint(manifest['datasets']['calibration']['simulation_seeds'],manifest['datasets']['test']['simulation_seeds'],'fresh seed overlap')
    names=['head/frozen_head.json','calibrator.json','calibration_freeze.json','manuscript_predictor_check.json',
           'evaluation/empirical_wis_test_independent_test.json','real/empirical_wis_real.json',
           'summary.json','RESULTS.md','independent_test_coverage.png','independent_test_coverage.pdf']
    result=dict(actual_manuscript_calibration_completed=True,original_cluster_job=12570262,
        n_calibration=2000,n_test=2000,predictor_unchanged_since_freeze=True,calibrator_unchanged_since_freeze=True,
        means_unchanged=True,real_medians_identical_to_pre_wis_reference=True,
        calibration_test_and_training_latent_ids_disjoint=True,simulation_seeds_disjoint=True,
        observation_streams_distinct=True,covariances_positive_semidefinite=True,
        simulator_replay=read('simulator_replay_pilot.json')['all_equal'],
        implementation_checks=read('implementation_validation.json'),
        artifacts_sha256={p:W.sha256(run/p) for p in names})
    W.write_json(run/'final_validation.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
