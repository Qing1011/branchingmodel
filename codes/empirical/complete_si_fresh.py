#!/usr/bin/env python3
"""Finish reporting after the running SI simulation/inference pipeline succeeds."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import si_config as S
sys.path.insert(0, str(S.TR))
import joint_wis as W

BASE = S.BASE / 'fresh_head_refit_20261202'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pipeline-pid', type=int, required=True)
    args = ap.parse_args()
    scripts = (PACKAGE_ROOT / 'codes/empirical')
    started = dict(pipeline_pid=args.pipeline_pid, completion_worker_pid=os.getpid(),
        original_encoder_training=False, expected_sensitivity_arms=5,
        source_code_sha256={name: W.sha256(scripts / name) for name in
                            ('si_fresh_refit.py', 'si_fresh_summary.py', 'complete_si_fresh.py')})
    W.write_json(BASE / f'completion_started_{os.getpid()}.json', started)
    jobs = [a['job'] for a in S.JOBS.values() if not a['primary']]
    start = time.monotonic()
    while not all((BASE / 'arms' / str(job) / 'validation.json').exists() for job in jobs):
        try:
            os.kill(args.pipeline_pid, 0)
        except ProcessLookupError:
            missing = [job for job in jobs if not (BASE / 'arms' / str(job) / 'validation.json').exists()]
            W.write_json(BASE / f'completion_failed_{os.getpid()}.json',
                         dict(reason='Pipeline exited before all arms passed validation', missing_jobs=missing))
            raise RuntimeError(f'Pipeline exited; incomplete arms: {missing}')
        if time.monotonic() - start > 24 * 3600:
            raise TimeoutError('SI pipeline has not completed within 24 hours')
        time.sleep(10)
    for name, digest in started['source_code_sha256'].items():
        assert W.sha256(scripts / name) == digest, f'Code changed: {name}'
    for job in jobs:
        run = BASE / 'arms' / str(job)
        v = relocated_json_loads((run / 'validation.json').read_text())
        assert v['completed'] and v['means_unchanged_by_wis'] and v['independent_test']
        assert W.sha256(run / 'head/frozen_head.json') == v['head_sha256']
        assert W.sha256(run / 'calibrator.json') == v['calibrator_sha256']
    env = dict(os.environ, MPLCONFIGDIR='/private/tmp/si_fresh_matplotlib',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    log = Path(tempfile.mkstemp(prefix='si-fresh-summary-', suffix='.log')[1])
    with log.open('w') as f:
        result = subprocess.run(['/opt/homebrew/Caskroom/miniforge/base/envs/atlas/bin/python', '-u',
                                 str(scripts / 'si_fresh_summary.py')], cwd=S.ROOT, env=env,
                                stdout=f, stderr=subprocess.STDOUT)
    W.write_new(BASE / f'final_summary_{os.getpid()}.log', log.read_bytes())
    if result.returncode:
        raise RuntimeError(f'Summary failed; see {log}')
    artifacts = ['summary.json', 'table_s3_wis_fresh_heads.csv', 'calibration_metrics.csv',
                 'coverage_curves.csv', 'conditional_coverage95.csv', 'si_coverage_curves.png',
                 'si_coverage_curves.pdf', 'si_conditional_coverage95.png', 'si_conditional_coverage95.pdf']
    W.write_json(BASE / 'pipeline_completed.json', dict(completed=True,
        n_fresh_sensitivity_heads=5, main_predictor_preserved=True,
        artifacts_sha256={name: W.sha256(BASE / name) for name in artifacts}))
    print(json.dumps(dict(completed=True, output=str(BASE)), indent=2), flush=True)


if __name__ == '__main__':
    main()
