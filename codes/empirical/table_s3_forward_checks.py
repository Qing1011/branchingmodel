#!/usr/bin/env python3
"""Fresh fixed-median forward checks for the complete WIS Table S3.

These simulations condition on each fitted median pair. They do not integrate
posterior parameter uncertainty and are not calibration/test observations.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import torch
import si_config as S
import prepare_manuscript as P
import si_fresh_refit as F
sys.path.insert(0, str(S.TR))
import obs_layer as OL

OUT = S.BASE / 'table_s3_complete_20261204'
N = 200
PT = None
RATIO = None


def one(task):
    arm, index, pre, post, seed, observation_seed = task
    path = OUT / 'replicates' / str(arm) / f'{index:03d}.json'
    if path.exists():
        record = relocated_json_loads(path.read_text())
        assert record['seed'] == seed and record['observation_seed'] == observation_seed
        assert record['r_pre'] == pre and record['r_post'] == post
        return record
    arr = P.simulate(pre, post, seed).astype(np.float32)
    x = torch.from_numpy(arr)
    lam = .12 * (x @ PT)
    lam = lam * RATIO
    generator = torch.Generator(device='cpu').manual_seed(observation_seed)
    observed = torch.poisson(lam, generator=generator)
    cases = int(observed.sum().item())
    counties = int((observed.sum(1) > 0).sum().item())
    record = dict(job=arm, replicate=index, seed=seed, observation_seed=observation_seed,
                  r_pre=pre, r_post=post, reported_cases=cases, counties_reached=counties,
                  latent_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    P.W.write_json(path, record)
    return record


def main():
    global PT, RATIO
    torch.set_num_threads(1)
    P.configure()
    estimates = relocated_json_loads((F.BASE / 'summary.json').read_text())['estimates']
    spec = dict(method='Forward simulation conditional on fitted pre/post median pair',
        integrates_posterior_parameter_uncertainty=False, n_per_arm=N,
        reference_cases=741484, reference_counties=2730, report_day_ascertainment=True,
        reporting='Poisson reporting surrogate, same delay kernel and ascertainment indexing as inference',
        prior_range=[.025, 20], window_start='2020-02-23', window_end='2020-04-18',
        changepoint='2020-03-15', independent_of_head_fitting_calibration_and_testing=True,
        latent_seed_base=1000000000, reporting_seed_base=1100000000,
        source_summary_sha256=P.W.sha256(F.BASE / 'summary.json'),
        simulator_sha256=P.W.sha256(P.IL.__file__), observation_code_sha256=P.W.sha256(OL.__file__))
    F.write_once(OUT / 'forward_check_specification.json', spec)
    context = P.context()
    original_schedule = context['schedule'].copy()
    PT = torch.tensor(OL.obs_matrix(21, 56, 77, 1.), dtype=torch.float32)
    all_records, summaries = [], []
    for ai, row in enumerate(estimates):
        arm = S.JOBS[row['job']]
        scale = .2348 if arm['primary'] else S.GROUPS[arm['group']]['scale']
        raw = np.load(P.SEEDC)
        schedule = np.zeros((3142, 70))
        offset = int((np.datetime64('2020-02-23') - np.datetime64('2020-01-13')) / np.timedelta64(1, 'D'))
        for ti in range(70):
            day = offset + ti - 14
            if 0 <= day < raw.shape[1]:
                schedule[:, ti] = scale * raw[:, day]
        context['schedule'] = schedule
        P.CONTEXT = context
        ratio = OL.phase_alpha_ratio(arm['alpha_pre'], arm['alpha_post'], .12, 56, 21)
        RATIO = torch.ones(56) if ratio is None else torch.tensor(ratio, dtype=torch.float32)
        tasks = [(arm['job'], i, row['r_pre'], row['r_post'], 1000000000 + ai * 10000 + i,
                  1100000000 + ai * 10000 + i) for i in range(N)]
        records = []
        with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context('fork')) as pool:
            futures = [pool.submit(one, task) for task in tasks]
            for i, result in enumerate(as_completed(futures), 1):
                records.append(result.result())
                if i % 50 == 0:
                    print(json.dumps(dict(job=arm['job'], completed=i, n=N)), flush=True)
        records.sort(key=lambda r: r['replicate'])
        counts = np.array([r['reported_cases'] for r in records])
        reached = np.array([r['counties_reached'] for r in records])
        q = lambda x: np.quantile(x, [.05, .5, .95]).tolist()
        summary = dict(job=arm['job'], n=N, cases_q05_q50_q95=q(counts),
                       cases_ratio_q05_q50_q95=q(counts / 741484),
                       counties_q05_q50_q95=q(reached), counties_fraction_q05_q50_q95=q(reached / 2730))
        summaries.append(summary); all_records.extend(records)
        print(json.dumps(summary), flush=True)
    P.W.write_json(OUT / 'forward_check_summary.json', dict(specification=spec, arms=summaries))
    with (OUT / 'forward_check_replicates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_records[0]));w.writeheader();w.writerows(all_records)
    assert len(all_records) == 1200
    assert len(set(r['seed'] for r in all_records)) == 1200
    print('All 1,200 fixed-median forward checks completed.', flush=True)


if __name__ == '__main__':
    main()
