#!/usr/bin/env python3
"""SI reanalysis with fixed recovered encoders and freshly fitted Bayesian heads.

Historical wide-prior fitting data are unavailable. This run is an explicitly
new head fit, not reconstruction of the old predictor. Calibration and test
outbreaks are independent of head fitting. The main WIS run is preserved.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import si_config as S
import prepare_manuscript as P
import joint_wis as W
import wis_workflow as WW

BASE = S.BASE / 'fresh_head_refit_20261202'
OLD = {'x2271': 'sim_out_seedc_x0227_m10_tau0',
       'x2384': 'sim_out_seedc_x0238_m10_tau0',
       'x2458': 'sim_out_seedc_x2458_m10_tau0'}
ROLES = ('training', 'calibration', 'test')
COUNTS = dict(training=6300, calibration=2000, test=2000)
CONTEXT = None


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if relocated_json_loads(path.read_text()) != data:
            raise ValueError(f'Existing run specification differs: {path}')
    else:
        W.write_json(path, data)


def context(group):
    c = P.context()
    raw = np.load(P.SEEDC)
    scale = S.GROUPS[group]['scale']
    c['schedule'] = np.zeros((3142, 70))
    offset = int((np.datetime64('2020-02-23') - np.datetime64('2020-01-13'))
                 / np.timedelta64(1, 'D'))
    for ti in range(70):
        day = offset + ti - 14
        if 0 <= day < raw.shape[1]:
            c['schedule'][:, ti] = scale * raw[:, day]
    return c


def set_context(c):
    global CONTEXT
    CONTEXT = c
    P.CONTEXT = c


def specification():
    return dict(
        analysis='Fresh Bayesian-head refit on recovered frozen SI encoders',
        original_wide_prior_fitting_data_available=False,
        original_predictor_reproduction_claimed=False,
        encoder_training_performed=False,
        head_fitting=COUNTS['training'], head_fit_split='5040 BLR fit / 1260 affine and temperature reference',
        calibration=COUNTS['calibration'], independent_test=COUNTS['test'],
        parameter_prior=dict(r_pre=[.025, 20.], r_post=[.025, 20.], independent=True),
        fresh_head_fitting_distribution='continuous independent log-uniform priors',
        calibration_test_design='10 x 10 joint grid; 20 outbreaks per cell per set',
        means_fixed_during_wis=True, main_run_preserved=str(S.PRIMARY),
        historical_results_comparison_only=str(S.BASE / 'sources/results'),
        model_selection='Five-fold grouped CV on calibration data only; no test-based selection',
        groups={g: dict(v, training_seed=700000000 + i * 10000000,
                        label_seed=800000000 + i * 10000000)
                for i, (g, v) in enumerate(S.GROUPS.items())},
        checkpoint_sha256={str(a['job']): W.sha256(S.checkpoint(a))
                           for a in S.JOBS.values() if not a['primary']},
        provenance_limit='Sensitivity DGP settings are recovered from matching seeding configurations '
                         'of older narrow-prior ensembles and checked by historical replay. The missing '
                         'wide-prior sensitivity ensembles cannot be replay-verified directly.')


def allocations(group, spec):
    group_spec = spec['groups'][group]
    rng = np.random.default_rng(group_spec['label_seed'])
    a = np.exp(rng.uniform(np.log(.025), np.log(20), COUNTS['training']))
    b = np.exp(rng.uniform(np.log(.025), np.log(20), COUNTS['training']))
    out = dict(training=[dict(index=i, r_pre=float(x), r_post=float(y),
                              seed=group_spec['training_seed'] + i)
                         for i, (x, y) in enumerate(zip(a, b))])
    cfg = torch.load(S.checkpoint(next(a for a in S.JOBS.values() if a['group'] == group)),
                     map_location='cpu', weights_only=False)['config']
    for role in ('calibration', 'test'):
        rows = []
        for x in cfg['r_prior']['r_test']:
            for y in cfg['r_prior2']['r_test']:
                for rep in range(20):
                    i = len(rows)
                    rows.append(dict(index=i, r_pre=x, r_post=y, replicate=rep,
                                     seed=group_spec[role + '_seed'] + i))
        out[role] = rows
    for role, rows in out.items():
        assert len(rows) == COUNTS[role]
        assert len(set(r['seed'] for r in rows)) == len(rows)
    for i, role in enumerate(ROLES):
        for other in ROLES[i + 1:]:
            W.require_disjoint([r['seed'] for r in out[role]], [r['seed'] for r in out[other]], 'role seeds')
    return out


def initialize():
    spec = specification()
    write_once(BASE / 'analysis_specification.json', spec)
    for group in S.GROUPS:
        write_once(BASE / 'groups' / group / 'allocation.json', allocations(group, spec))
    return spec


def pilot():
    initialize()
    results = []
    main_cfg = relocated_json_loads((P.HIST / 'jhu56_train/dgp_config.json').read_text())
    for group in S.GROUPS:
        saved = BASE / 'groups' / group / 'simulator_pilot.json'
        if saved.exists():
            record = relocated_json_loads(saved.read_text())
            assert record['all_equal'] and record['simulator_sha256'] == W.sha256(P.IL.__file__)
            assert record['source_config']['sha256'] == W.sha256(record['source_config']['path'])
            results.append(record)
            continue
        directory = S.T7 / 'two_phase_sim' / OLD[group] / 'jhu56_train'
        cfg = relocated_json_loads((directory / 'dgp_config.json').read_text())
        assert cfg['seedc_scale'] == S.GROUPS[group]['scale']
        # seedc_power was omitted when the generator default was power one.
        for key, value in main_cfg.items():
            if key == 'seedc_scale':
                continue
            assert cfg.get(key, 1. if key == 'seedc_power' else None) == value, (group, key)
        labels = list(relocated_dict_reader((directory / 'labels.csv').open()))
        rng = np.random.default_rng(7)
        a = np.exp(rng.uniform(np.log(.025), np.log(2), len(labels)))
        b = np.exp(rng.uniform(np.log(.025), np.log(2), len(labels)))
        set_context(context(group))
        checks = []
        for i in (0, 1, len(labels) - 1):
            assert np.isclose(float(labels[i]['r']), a[i], rtol=5e-6)
            assert np.isclose(float(labels[i]['r_post']), b[i], rtol=5e-6)
            arr = P.simulate(a[i], b[i], 1000 + i)
            with gzip.open(directory / f'NewInf_{i}.npy.gz', 'rb') as f:
                old = np.load(f)
            check = dict(group=group, index=i, equal=bool(np.array_equal(arr, old)),
                         maximum_absolute_error=float(np.max(abs(arr - old))))
            checks.append(check)
            print(json.dumps(check), flush=True)
        record = dict(group=group, narrow_prior_replay=True, all_equal=all(c['equal'] for c in checks),
                      checks=checks, source_config=WW.source(directory / 'dgp_config.json'),
                      simulator_sha256=W.sha256(P.IL.__file__), config=cfg,
                      wide_prior_replay_available=False)
        W.write_json(BASE / 'groups' / group / 'simulator_pilot.json', record)
        if not record['all_equal']:
            raise ValueError(f'Historical narrow-prior replay failed: {group}')
        results.append(record)
    W.write_json(BASE / 'simulator_pilots.json', dict(all_equal=True, groups=results))


def generate(group, workers):
    gp = BASE / 'groups' / group
    if (gp / 'simulation_outputs.json').exists():
        records = relocated_json_loads((gp / 'simulation_outputs.json').read_text())
        assert len(records) == sum(COUNTS.values())
        for r in records:
            assert W.sha256(gp / 'raw' / r['role'] / f"NewInf_{r['index']}.npy.gz") == r['sha256']
        print(f'Reusing verified generated outbreaks for {group}', flush=True)
        return
    check = relocated_json_loads((gp / 'simulator_pilot.json').read_text())
    assert check['all_equal'] and check['simulator_sha256'] == W.sha256(P.IL.__file__)
    set_context(context(group))
    allocation = relocated_json_loads((gp / 'allocation.json').read_text())
    tasks = []
    for role in ROLES:
        directory = gp / 'raw' / role
        directory.mkdir(parents=True, exist_ok=True)
        for r in allocation[role]:
            tasks.append((role, r['index'], r['r_pre'], r['r_post'], r['seed'], str(directory)))
    records = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        futures = [pool.submit(P.generate_one, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if i % 100 == 0 or i == len(tasks):
                progress = dict(group=group, complete=i, total=len(tasks), seconds=time.monotonic() - start)
                W.write_json(gp / 'progress' / f'generation_{os.getpid()}_{i:05d}.json', progress)
                print(json.dumps(progress), flush=True)
    W.write_json(gp / 'simulation_outputs.json', sorted(records, key=lambda r: (r['role'], r['index'])))


def assemble(group):
    from torch_geometric.data import Data
    gp = BASE / 'groups' / group
    allocation = relocated_json_loads((gp / 'allocation.json').read_text())
    digests = {}
    (gp / 'data').mkdir(exist_ok=True)
    for role in ROLES:
        target = gp / 'data' / f'{role}.pt'
        if not target.exists():
            rows = []
            for r in allocation[role]:
                path = gp / 'raw' / role / f"NewInf_{r['index']}.npy.gz"
                with gzip.open(path, 'rb') as f:
                    arr = np.load(f)
                assert arr.shape == (3142, 77) and np.isfinite(arr).all() and np.min(arr) >= 0
                rows.append(Data(x=torch.from_numpy(arr),
                                 y=torch.log(torch.tensor([r['r_pre'], r['r_post']], dtype=torch.float32)),
                                 alpha=torch.tensor([.12], dtype=torch.float32)))
            tmp = target.with_suffix('.partial')
            torch.save(rows, tmp)
            os.replace(tmp, target)
            del rows
        digests[role] = W.sha256(target)
    original = relocated_json_loads((gp / 'simulator_pilot.json').read_text())['config']
    contract = dict(original['dgp_contract'], window_start='2020-02-23', t_window=56, tau_r=21,
                    mobility_sha256=W.sha256(P.MOBILITY), rt_sha256=W.sha256(P.RT),
                    generation_pmf_sha256=W.sha256(P.GI),
                    seeding=dict(file_sha256=W.sha256(P.SEEDC), scale=S.GROUPS[group]['scale'],
                                 start='2020-01-13', stochastic=True, power=1, source_mode='none', source_scale=0),
                    importation=dict(M=0, S=0, tau_imp=21, half_life=13.5, post_scale=1),
                    nuisances=original['fixed_nuisance'], destination_mode='per_offspring',
                    population_sha256=W.sha256(P.INPUTS / 'pop_new.csv'), simulator_sha256=W.sha256(P.IL.__file__))
    for arm in S.JOBS.values():
        if arm['primary'] or arm['group'] != group:
            continue
        run = BASE / 'arms' / str(arm['job'])
        sources = dict(checkpoint=WW.source(S.checkpoint(arm)), mobility=WW.source(P.MOBILITY),
                       training=dict(path=str(gp / 'data/training.pt'), sha256=digests['training']))
        datasets = {role: dict(sha256=digests[role], simulation_contract=contract,
                              simulation_seeds=[r['seed'] for r in allocation[role]],
                              previously_inspected=(role == 'training')) for role in ROLES}
        write_once(run / 'simulation_manifest.json', dict(schema=WW.MANIFEST_SCHEMA, sources=sources, datasets=datasets,
                    analysis='Fresh head fitting; original encoder unchanged; no original-head reproduction claim'))


def analyze(group):
    gp = BASE / 'groups' / group
    env = dict(os.environ, R_LO='.025', R_HI='20', R_LO2='.025', R_HI2='20',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               A_T_PT=str(P.MOBILITY), PEI_ROOT=str(P.INPUTS), PEI_DATA=str(P.ROOT / 'data'),
               PEI_WINDOW_START='2020-02-23')
    live = Path(tempfile.mkdtemp(prefix='si-fresh-head-'))

    def command(run, name, args, outputs):
        exists = [p.exists() for p in outputs]
        if all(exists):
            print(f'Reusing {run.name}/{name}', flush=True)
            return
        if any(exists):
            raise ValueError(f'Partial outputs in {run}/{name}; inspect before retrying')
        logpath = live / f'{run.name}_{name}.log'
        with logpath.open('w') as log:
            proc = subprocess.Popen([sys.executable, '-u', *map(str, args)], env=env, cwd=P.ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line); log.flush(); print(line, end='', flush=True)
            code = proc.wait()
        (run / 'logs').mkdir(exist_ok=True)
        W.write_new(run / 'logs' / f'{name}_{os.getpid()}.log', logpath.read_bytes())
        if code:
            raise RuntimeError(f'{name} failed for {run}')

    for arm in S.JOBS.values():
        if arm['primary'] or arm['group'] != group:
            continue
        run = BASE / 'arms' / str(arm['job'])
        common = [S.TR / 'eval_two_phase.py', '--ckpt', S.checkpoint(arm), '--A-pt', P.MOBILITY,
                  '--device', 'mps', '--amp-bfloat16', '--torch-threads', '4']
        head = run / 'head/frozen_head.json'
        # Head and calibration export in the same deterministic evaluator pass.
        command(run, 'head_and_calibration', common + ['--train-pt', gp / 'data/training.pt',
                '--wis-calibration-pt', gp / 'data/calibration.pt', '--wis-source-manifest', run / 'simulation_manifest.json',
                '--wis-export-dir', run / 'head', '--out-name', 'fresh_head_calibration'],
                [head, run / 'head/calibration.npz', run / 'head/fresh_head_calibration.json'])
        command(run, 'wis_fit', [(PACKAGE_ROOT / 'codes/empirical/si_fresh_refit.py').with_name('run.py'), 'fit', '--calibration', run / 'head/calibration.npz',
                               '--out', run / 'calibrator.json'], [run / 'calibrator.json'])
        write_once(run / 'calibration_freeze.json', dict(head_sha256=W.sha256(head),
                   calibrator_sha256=W.sha256(run / 'calibrator.json'),
                   calibration_bundle_sha256=W.sha256(run / 'head/calibration.npz'),
                   recorded_before_independent_test_prediction=True))
        frozen = common + ['--wis-head', head, '--wis-calibrator', run / 'calibrator.json']
        report = run / 'evaluation/empirical_wis_test_independent_test.json'
        command(run, 'test', frozen + ['--test-pt', gp / 'data/test.pt', '--wis-source-manifest', run / 'simulation_manifest.json',
                '--wis-export-dir', run / 'evaluation', '--out-name', 'empirical_wis_test'],
                [report, run / 'evaluation/test.npz', run / 'evaluation/empirical_wis_test.json'])
        command(run, 'real', frozen + ['--wis-test-report', report, '--real-jhu', '--wis-export-dir', run / 'real',
                '--out-name', 'empirical_wis_real'], [run / 'real/empirical_wis_real.json', run / 'real/real.npz'])
        validate_arm(arm)


def validate_arm(arm):
    run = BASE / 'arms' / str(arm['job'])
    headpath = run / 'head/frozen_head.json'
    h = relocated_json_loads(headpath.read_text())
    freeze = relocated_json_loads((run / 'calibration_freeze.json').read_text())
    cal = W.load_calibrator(run / 'calibrator.json')
    cb = W.load_bundle(run / 'head/calibration.npz')
    tb = W.load_bundle(run / 'evaluation/test.npz')
    rb = W.load_bundle(run / 'real/real.npz')
    test = relocated_json_loads((run / 'evaluation/empirical_wis_test_independent_test.json').read_text())
    assert W.sha256(headpath) == freeze['head_sha256']
    assert W.sha256(run / 'calibrator.json') == freeze['calibrator_sha256'] == test['calibrator_sha256']
    assert test['independent_test'] and test['means_unchanged']
    assert len(cb['y']) == len(tb['y']) == 2000 and h['n_training'] == 6300
    W.require_disjoint(cb['groups'], tb['groups'], 'calibration/test')
    for b in (cb, tb, rb):
        means, cov = W.predict(cal, b['features'], b['mu'], b['epistemic_cov'])
        np.testing.assert_array_equal(means, b['mu'])
        W.validate_covariance(cov)
    for b in (cb, tb):
        W.require_disjoint(b['groups'], h['training_outbreak_ids'], 'head fitting overlap')
    hist = relocated_json_loads((S.BASE / 'sources/results' / f"eval2p_{arm['tag']}.json").read_text())['real']
    real = relocated_json_loads((run / 'real/empirical_wis_real.json').read_text())['real']
    W.write_json(run / 'validation.json', dict(completed=True, fresh_head_refit=True,
        original_encoder_sha256=W.sha256(S.checkpoint(arm)), predictor_id=h['predictor_id'],
        means_unchanged_by_wis=True, independent_test=True, calibration_test_fitting_ids_disjoint=True,
        head_sha256=W.sha256(headpath), calibrator_sha256=W.sha256(run / 'calibrator.json'),
        test_report_sha256=W.sha256(run / 'evaluation/empirical_wis_test_independent_test.json'),
        archived_medians={k: hist[k]['median'] for k in ('r_pre', 'r_post', 'ratio')},
        fresh_head_medians={k: real[k]['median'] for k in ('r_pre', 'r_post', 'ratio')},
        median_changes_due_to_head_refitting={k: real[k]['median'] / hist[k]['median'] - 1
                                             for k in ('r_pre', 'r_post', 'ratio')}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('initialize', 'pilot', 'generate', 'assemble', 'analyze', 'all'))
    ap.add_argument('--group', choices=tuple(S.GROUPS))
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(1)
    P.configure()
    initialize()
    if args.stage == 'initialize':
        print(BASE, flush=True)
        return
    if args.stage in ('pilot', 'all'):
        if not (BASE / 'simulator_pilots.json').exists():
            pilot()
        if args.stage == 'pilot':
            return
    for group in ([args.group] if args.group else S.GROUPS):
        if args.stage in ('generate', 'all'):
            generate(group, args.workers)
        if args.stage in ('assemble', 'all'):
            assemble(group)
        if args.stage in ('analyze', 'all'):
            analyze(group)


if __name__ == '__main__':
    main()
