#!/usr/bin/env python3
"""Complete manuscript verification, WIS calibration, evaluation and reporting."""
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
ROOT=PACKAGE_ROOT
sys.path.insert(0,str((PACKAGE_ROOT / 'codes/empirical')))
import joint_wis as W


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();run=args.run.resolve();scripts=(PACKAGE_ROOT / 'codes/empirical')
    tmp=Path(tempfile.mkdtemp(prefix='manuscript-wis-'))
    print('Live logs:',tmp,flush=True)
    env=dict(os.environ,R_LO='.025',R_HI='20',R_LO2='.025',R_HI2='20',
             OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
             MPLCONFIGDIR='/private/tmp/realworld_wis_matplotlib')
    (run/'logs').mkdir(exist_ok=True)
    def command(name,python,script):
        path=tmp/(name+'.log')
        with path.open('w') as log:
            child=subprocess.Popen([str(python),'-u',str(scripts/script),'--run',str(run)],
                env=env,cwd=PACKAGE_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in child.stdout:
                log.write(line);log.flush();print(line,end='',flush=True)
            result=child.wait()
        W.write_new(run/'logs'/f'{name}_{os.getpid()}.log',path.read_bytes())
        if result: raise RuntimeError(f'{name} failed; see published log')
    start=time.monotonic()
    while not (run/'head/frozen_head.json').exists():
        if time.monotonic()-start>3600:raise TimeoutError('Predictor freeze did not finish')
        time.sleep(5)
    if not (run/'manuscript_predictor_check.json').exists():
        command('verify_manuscript',sys.executable,'verify_manuscript.py')
    check=relocated_json_loads((run/'manuscript_predictor_check.json').read_text())
    if not check['passed']:raise ValueError('Manuscript predictor check failed; calibration not started')
    command('run_manuscript',sys.executable,'run_manuscript.py')
    if not (run/'RESULTS.md').exists():
        command('summarize_manuscript','/opt/homebrew/Caskroom/miniforge/base/envs/atlas/bin/python','summarize_manuscript.py')
    if not (run/'final_validation.json').exists():
        command('validate_manuscript',sys.executable,'validate_manuscript.py')
    print('Manuscript-model calibration, independent testing and final validation completed.',flush=True)


if __name__=='__main__':main()
