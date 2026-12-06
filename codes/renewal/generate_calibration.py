"""Generate a separate 21 x 120 WIS cohort for the existing renewal/NB benchmark.

The archived simulator is copied verbatim and its inputs are used unchanged.
Existing fitting, model-selection and test outbreaks are read only.
"""
from __future__ import annotations
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader


import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import csv

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import scipy

RUN = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')
ROOT = PACKAGE_ROOT
LEGACY = (PACKAGE_ROOT / 'data/renewal_reference')
REFERENCE = (PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/runs/r0.025_id1/config.json')
DATA = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B')
RECORDS = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/records')
SNAPSHOT = (PACKAGE_ROOT / 'codes/renewal/source_snapshot')
N_PER_R = 120
WORKERS = 4
SEED_BASE = 2_000_000_000
SEED_STRIDE = 10_000
MODE = 'theirmodel'
_SIM = None
_INPUTS = None


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(array):
    return hashlib.sha256(np.asarray(array, dtype='<i4').tobytes(order='C')).hexdigest()


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2) + '\n').encode())


def grid():
    values = relocated_json_loads((PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/runs/r0.025_id1/config.json').read_text())['grid_r']
    assert len(values) == 21 and values[0] == .025 and values[-1] == 20
    return values


def initialize():
    global _SIM, _INPUTS
    os.environ['W_AVG_NPY'] = str((PACKAGE_ROOT / 'data/renewal_reference/data/W_avg.npy'))
    os.environ['POP_CSV'] = str((PACKAGE_ROOT / 'data/renewal_reference/data/pop_new.csv'))
    spec = importlib.util.spec_from_file_location('frozen_renewal_metapop_sim', (PACKAGE_ROOT / 'codes/renewal/source_snapshot/metapop_sim.py'))
    _SIM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_SIM)
    _INPUTS = _SIM.load_inputs()


def load_outbreak(path):
    with gzip.open(path, 'rb') as handle:
        return np.load(handle, allow_pickle=False)


def prepare():
    for folder in ((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B'), (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/records'), (PACKAGE_ROOT / 'codes/renewal/source_snapshot')):
        folder.mkdir(parents=True, exist_ok=True)
    sources = [(PACKAGE_ROOT / 'codes/renewal/metapop_sim.py'), (PACKAGE_ROOT / 'codes/renewal/gen_dataset.py'),
               (PACKAGE_ROOT / 'data/renewal_reference/data/W_avg.npy'), (PACKAGE_ROOT / 'data/renewal_reference/data/pop_new.csv'),
               (PACKAGE_ROOT / 'data/renewal_reference/data/train_B_cluster/labels.csv'), (PACKAGE_ROOT / 'data/renewal_reference/data/test_B_cluster/labels.csv'), (PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/runs/r0.025_id1/config.json')]
    for name in ('metapop_sim.py', 'gen_dataset.py'):
        source, target = (PACKAGE_ROOT / 'codes/renewal') / name, (PACKAGE_ROOT / 'codes/renewal/source_snapshot') / name
        if target.exists():
            assert target.read_bytes() == source.read_bytes()
        else:
            shutil.copyfile(source, target)
    specification = dict(
        role='fresh_WIS_calibration_only', created_utc=now(),
        n_outbreaks=21*N_PER_R, grid_r=grid(), realizations_per_r=N_PER_R,
        generating_model='renewal/NB metapopulation benchmark', mode=MODE,
        reproduction_number=2.5, horizon_days=60, counties=3142,
        initial_seed_counties=[1858, 228, 1229, 2969], initial_seed_counts=[50, 50, 20, 20],
        generation_interval='Original discretized Gamma: mean=6.0, sd=2.6, K=40',
        observation='Fully observed true daily infections; no reporting thinning',
        acceptance_rule='Same as archived generator: at least five counties ever infected',
        seed_base=SEED_BASE, seed_stride=SEED_STRIDE,
        seed_definition='seed_base + (grid_index*120 + realization)*seed_stride + retry',
        max_attempts_per_outbreak=SEED_STRIDE,
        retry_note='Fresh non-overlapping blocks; every attempted seed is reserved within its outbreak block',
        historical_generator_seed_definition='1000 + parameter_index*100000 + realization; dud retries increment by 777',
        feature_window_zero_based=[10,59], feature_transform='log1p(integer infections converted to float32)',
        storage='NewInf_<idx>.npy.gz, int32, county x day; labels.csv has idx,r',
        workers=WORKERS, python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        source_sha256={str(p.relative_to(PACKAGE_ROOT)):digest(p) for p in sources},
        source_snapshot_sha256={p.name:digest(p) for p in (PACKAGE_ROOT / 'codes/renewal/source_snapshot').iterdir() if p.is_file()},
        predictor_changed=False, WIS_fitted=False,
        scope='Generate calibration data only. No model fitting, WIS optimization, comparator rerun or manuscript edits.',
    )
    existing = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/specification.json')
    if existing.exists():
        prior = relocated_json_loads(existing.read_text())
        for key in ('grid_r','realizations_per_r','seed_base','seed_stride','source_sha256'):
            assert prior[key] == specification[key], key
    else:
        write_json(existing, specification)
    initialize()
    W, pop, di, dp = _INPUTS
    pilots = []
    # Replay six archived records, including both dataset endpoints and mixed parameters.
    for dataset, indices in [('train_B_cluster',[0,1234,6299]), ('test_B_cluster',[0,175,399])]:
        rows = list(relocated_dict_reader(((PACKAGE_ROOT / 'data/renewal_reference/data')/dataset/'labels.csv').open()))
        for idx in indices:
            row = rows[idx]
            assert int(row['idx']) == idx
            r = float(row['r'])
            si, rank = (idx,0) if dataset.startswith('train') else divmod(idx,50)
            initial_seed = 1000 + si*100000 + rank
            target = load_outbreak((PACKAGE_ROOT / 'data/renewal_reference/data')/dataset/f'NewInf_{idx}.npy.gz')
            for retry in range(50):
                seed = initial_seed + retry*777
                array = _SIM.simulate(r,MODE,di,dp,pop,es_idx=seed)
                if (array.sum(axis=1)>0).sum() >= 5:
                    break
            else:
                raise RuntimeError('Historical pilot could not reproduce acceptance')
            assert np.array_equal(array,target), (dataset,idx,r,seed)
            pilots.append(dict(dataset=dataset,idx=idx,r=r,seed=seed,retries=retry,
                               exact_array_match=True,array_sha256=array_digest(array)))
            print(f'PILOT exact replay: {dataset} idx={idx} r={r:g}',flush=True)
    assert W.shape == (3142,3142) and len(pop) == 3142
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/simulator_validation.json'),dict(
        status='passed',n_exact_replays=len(pilots),replays=pilots,
        simulator_source_unchanged=digest((PACKAGE_ROOT / 'codes/renewal/metapop_sim.py'))==digest((PACKAGE_ROOT / 'codes/renewal/source_snapshot/metapop_sim.py')),
        full_historical_array_identity_check='To be completed after generation',finished_utc=now()))
    print('PREPARED: 21 x 120 calibration outbreaks; source simulator replay passed.',flush=True)


def one_outbreak(task):
    idx,gi,r,rank = task
    record_path = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/records')/f'{idx:04d}.json'
    target = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B')/f'NewInf_{idx}.npy.gz'
    if record_path.exists():
        record = relocated_json_loads(record_path.read_text())
        assert record['idx']==idx and record['r']==r and record['realization']==rank
        assert target.exists() and digest(target)==record['file_sha256']
        return record
    _, pop, di, dp = _INPUTS
    initial_seed = SEED_BASE + idx*SEED_STRIDE
    for retry in range(SEED_STRIDE):
        seed = initial_seed+retry
        array = _SIM.simulate(r,MODE,di,dp,pop,es_idx=seed)
        touched = int((array.sum(axis=1)>0).sum())
        if touched >= 5:
            break
    else:
        raise RuntimeError(f'Calibration task {idx} exhausted its seed block')
    assert array.shape==(3142,60) and array.dtype==np.int64
    assert array.min()>=0 and array.max()<=np.iinfo(np.int32).max
    assert int(array[:,0].sum())==140
    buffer = io.BytesIO()
    np.save(buffer,array.astype(np.int32),allow_pickle=False)
    atomic_bytes(target,gzip.compress(buffer.getvalue(),compresslevel=6,mtime=0))
    record = dict(idx=idx,grid_index=gi,r=r,realization=rank,seed_initial=initial_seed,
        seed_used=seed,retries=retry,shape=list(array.shape),dtype='int32',
        total_infections=int(array.sum()),counties_touched=touched,
        file=f'data/calibration_B/{target.name}',file_sha256=digest(target),
        array_sha256=array_digest(array),compressed_bytes=target.stat().st_size)
    write_json(record_path,record)
    return record


def generate():
    assert relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/simulator_validation.json')).read_text())['status']=='passed'
    spec = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/specification.json')).read_text())
    for path, sha in spec['source_sha256'].items():
        assert digest(PACKAGE_ROOT/path)==sha
    tasks = [(gi*N_PER_R+rank,gi,r,rank) for gi,r in enumerate(grid()) for rank in range(N_PER_R)]
    started = time.perf_counter()
    records=[]
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/progress.json'),dict(status='generating',completed=0,total=len(tasks),started_utc=now()))
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
        pending = [pool.submit(one_outbreak,t) for t in tasks]
        for future in as_completed(pending):
            records.append(future.result())
            n=len(records)
            if n%60==0 or n==len(tasks):
                seconds=time.perf_counter()-started
                write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/progress.json'),dict(status='generating' if n<len(tasks) else 'generation_complete_pending_validation',
                    completed=n,total=len(tasks),elapsed_seconds=seconds,updated_utc=now()))
                print(f'GENERATED {n}/{len(tasks)} ({seconds:.1f}s)',flush=True)
    records.sort(key=lambda x:x['idx'])
    buffer=io.StringIO(newline='')
    writer=csv.writer(buffer)
    writer.writerow(['idx','r'])
    writer.writerows((d['idx'],format(d['r'],'.12g')) for d in records)
    atomic_bytes((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B/labels.csv'),buffer.getvalue().encode())
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/generation_manifest.json'),dict(n=len(records),records=records,
        elapsed_seconds=time.perf_counter()-started,finished_utc=now()))
    print('GENERATION FINISHED; verifying saved arrays and historical independence next.',flush=True)


def verify():
    started=time.perf_counter()
    spec=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/specification.json')).read_text())
    manifest=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/generation_manifest.json')).read_text())
    records=manifest['records']
    assert len(records)==21*N_PER_R
    assert len(list((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B').glob('NewInf_*.npy.gz')))==len(records)
    assert len({d['seed_used'] for d in records})==len(records)
    assert len({d['array_sha256'] for d in records})==len(records)
    expected_counts={r:N_PER_R for r in grid()}
    assert dict(Counter(d['r'] for d in records))==expected_counts
    labels=list(relocated_dict_reader(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B/labels.csv')).open()))
    assert [(int(d['idx']),float(d['r'])) for d in labels]==[(d['idx'],d['r']) for d in records]
    for i,d in enumerate(records):
        path=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/d['file']
        assert digest(path)==d['file_sha256']
        array=load_outbreak(path)
        assert array.shape==(3142,60) and array.dtype==np.int32 and array.min()>=0
        assert int(array[:,0].sum())==140 and int(array.sum())==d['total_infections']
        assert (array.sum(axis=1)>0).sum()==d['counties_touched']>=5
        assert array_digest(array)==d['array_sha256']
        assert d['seed_initial']==SEED_BASE+d['idx']*SEED_STRIDE
        assert d['seed_initial']<=d['seed_used']<d['seed_initial']+SEED_STRIDE
        if (i+1)%420==0:
            print(f'VERIFIED fresh files {i+1}/{len(records)}',flush=True)
    fresh_hashes={d['array_sha256'] for d in records}
    historical=[]
    for dataset,n in [('train_B_cluster',6300),('test_B_cluster',400)]:
        rows=list(relocated_dict_reader(((PACKAGE_ROOT / 'data/renewal_reference/data')/dataset/'labels.csv').open()))
        assert len(rows)==n
        for j,row in enumerate(rows):
            idx=int(row['idx']); path=(PACKAGE_ROOT / 'data/renewal_reference/data')/dataset/f'NewInf_{idx}.npy.gz'
            h=array_digest(load_outbreak(path))
            assert h not in fresh_hashes, (dataset,idx,'identical historical outbreak')
            historical.append(dict(dataset=dataset,idx=idx,r=float(row['r']),array_sha256=h))
            if (j+1)%1000==0:
                print(f'CHECKED historical identity: {dataset} {j+1}/{n}',flush=True)
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/historical_array_hashes.json'),dict(n=len(historical),records=historical))
    initialize()
    _,pop,di,dp=_INPUTS
    replayed=[]
    for idx in (0,1259,2519):
        d=records[idx]
        array=_SIM.simulate(d['r'],MODE,di,dp,pop,es_idx=d['seed_used'])
        assert array_digest(array)==d['array_sha256']
        replayed.append(idx)
    for path, sha in spec['source_sha256'].items():
        assert digest(PACKAGE_ROOT/path)==sha, (path,'source changed')
    by_r=[]
    for gi,r in enumerate(grid()):
        group=[d for d in records if d['grid_index']==gi]
        by_r.append(dict(r=r,n=len(group),retries=sum(d['retries'] for d in group),
            total_infections_q05_q50_q95=np.quantile([d['total_infections'] for d in group],[.05,.5,.95]).tolist(),
            counties_touched_q05_q50_q95=np.quantile([d['counties_touched'] for d in group],[.05,.5,.95]).tolist()))
    validation=dict(status='passed',n_calibration=len(records),grid_r=grid(),realizations_per_r=N_PER_R,
        all_saved_arrays_checked=True,all_file_hashes_checked=True,
        source_inputs_unchanged=True,exact_historical_simulator_replays=6,
        new_deterministic_replay_indices=replayed,historical_arrays_checked=len(historical),
        no_identical_outbreaks_with_training_or_test=True,no_duplicate_fresh_arrays=True,
        disjoint_outbreak_seed_blocks=True,calibration_seed_range=[SEED_BASE,SEED_BASE+len(records)*SEED_STRIDE-1],
        total_retry_attempts=sum(d['retries'] for d in records),
        compressed_dataset_bytes=sum(d['compressed_bytes'] for d in records),
        by_r=by_r,verification_seconds=time.perf_counter()-started,finished_utc=now(),
        WIS_fitted=False,predictor_changed=False)
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/validation.json'),validation)
    artifacts=['specification.json','code/generate_calibration.py','code/source_snapshot/metapop_sim.py',
        'code/source_snapshot/gen_dataset.py','data/calibration_B/labels.csv','results/simulator_validation.json',
        'results/generation_manifest.json','results/historical_array_hashes.json','results/validation.json']
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/completed.json'),dict(status='complete',n_outbreaks=len(records),finished_utc=now(),
        artifact_sha256={p:digest((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/p) for p in artifacts}))
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/progress.json'),dict(status='complete',completed=len(records),total=len(records),updated_utc=now()))
    print(json.dumps({k:v for k,v in validation.items() if k!='by_r'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','generate','verify','all'])
    args=parser.parse_args()
    phases=[prepare,generate,verify] if args.phase=='all' else [globals()[args.phase]]
    for phase in phases:
        phase()
