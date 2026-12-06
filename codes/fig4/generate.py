"""Generate exactly 200 new test outbreaks for each of the 63 conditions."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import io
import json
import os
import time
import zipfile
import numpy as np
from simulator import Simulator, R_VALUES, R0_VALUES, MASTER_SEED, test_seed
from io_utils import write_bytes, write_json

OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
SIMULATOR = None


def initialize():
    global SIMULATOR
    SIMULATOR = Simulator(np.load((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/data/mobility.npy')), np.load((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/data/population.npy')))


def run_group(task):
    i, j = task
    r0, r = R0_VALUES[i], R_VALUES[j]
    destination = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / f'data/test_R0-{r0}_r-{r}.npz'
    if destination.exists():
        payload = destination.read_bytes()
        try:
            with np.load(io.BytesIO(payload)) as existing:
                assert existing['counts'].shape == (200, 3142, 60)
                assert np.array_equal(existing['seed_namespace'], [MASTER_SEED, 1, i, j])
            return dict(R0=r0, r=r, file=str(destination.relative_to((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200'))), resumed=True, n=200,
                        sha256=hashlib.sha256(payload).hexdigest())
        except (zipfile.BadZipFile, ValueError, EOFError, AssertionError, KeyError):
            print(f'Regenerating invalid saved file: {destination.name}', flush=True)
    start = time.time()
    counts = np.stack([SIMULATOR.run(r, r0, test_seed(i, j, k)).astype(np.uint32) for k in range(200)])
    assert counts.shape == (200, 3142, 60) and np.all(counts[:, 1858, 0] == 100)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, counts=counts, R0=r0, true_r=r,
                        realization=np.arange(200), seed_namespace=np.array([MASTER_SEED, 1, i, j], dtype=np.uint64))
    write_bytes(destination, buffer.getvalue())
    return dict(R0=r0, r=r, file=str(destination.relative_to((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200'))), n=200,
                elapsed_seconds=time.time()-start,
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    checks = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/simulator_validation.json')).read_text())
    assert checks['all_passed']
    reconstruction = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/frozen_model_reconstruction.json')).read_text())
    assert all(reconstruction[str(r0)]['raw_grid_exact_matches'] == 126 for r0 in R0_VALUES)
    start = time.time()
    report = dict(master_seed=MASTER_SEED, seed_tuple='[master_seed, 1, R0_index, r_index, realization_index]',
                  pilot_namespace=0, final_test_namespace=1, test_outbreaks_per_condition=200,
                  total_conditions=63, results=[])
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        jobs = [pool.submit(run_group, (i, j)) for i in range(3) for j in range(21)]
        for job in as_completed(jobs):
            result = job.result()
            report['results'].append(result)
            write_json((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/simulation_progress.json'), report)
            print(f"Completed {len(report['results'])}/63: R0={result['R0']} r={result['r']} ({result.get('elapsed_seconds', 0):.1f}s)", flush=True)
    report.update(total_outbreaks=12600, elapsed_seconds=time.time()-start, complete=True)
    report['results'].sort(key=lambda x: (x['R0'], x['r']))
    write_json((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/simulation_manifest.json'), report)
    print(f'All 12,600 outbreaks generated in {time.time()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
