"""Full perturbation rerun with frozen WIS heads and 200 outbreaks per cell.

Reuses the independent 200-outbreak baseline from the WIS baseline experiment.
Every perturbation outbreak is new and excluded from both archived experiments.
No WIS fitting, GNN training, or hyperparameter selection is performed here.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import argparse
import csv
import gc
import hashlib
import json
import multiprocessing
import time
import numpy as np
import torch
import run_wis_calibration as R
import wis_calibration as C

HERE = (PACKAGE_ROOT / 'codes/sensitivity')
WORK = external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/_archive')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(r, calibration):
    with np.load(calibration / f"features_r-{r}.npz") as saved:
        features, disp, seed, ei, ew = [saved[k] for k in ("features", "disp", "seed", "ei", "ew")]
    fit = seed < 240
    center, scale = features[fit].mean(0), features[fit].std(0) + 1e-8
    phi = np.column_stack([(features-center)/scale, np.ones(len(features))])
    # Deterministically reproduce the original frozen BLR parameters from cached features.
    m, ainv, _, beta = R.M.evidence_blr(phi[fit], np.log(disp[fit]))
    metadata = relocated_json_loads((calibration / f"fit_r-{r}.json").read_text())
    fitted = {}
    for name in ("wis_global", "wis_adaptive"):
        saved = torch.load(calibration / f"{name}_r-{r}.pt", map_location="cpu", weights_only=True)
        meta = saved["metadata"]
        assert meta["r_context"] == r
        model = C.ScaleNet(meta["n_inputs"], meta["initial_sd"], meta["adaptive"]).double()
        model.load_state_dict(saved["state_dict"])
        model.eval()
        fitted[name] = (model, meta)
    encoder_dir = (PACKAGE_ROOT / 'data/baseline/checkpoints/fig5a')
    return dict(model=R.load_encoder(r, encoder_dir), ei=torch.as_tensor(ei), ew=torch.as_tensor(ew),
                center=center, scale=scale, m=m, ainv=ainv, beta=beta,
                temperature=metadata["baseline"]["temperature"], fitted=fitted)


def run_r(r, calibration_str, out_str, reps, eval_tag):
    torch.set_num_threads(1)
    calibration, out = Path(calibration_str), Path(out_str)
    start = time.monotonic()
    state = load_frozen(r, calibration)
    with (calibration / f"fresh_predictions_r-{r}.csv").open() as handle:
        baseline = [x for x in relocated_dict_reader(handle) if x["axis"] == "baseline"]
    assert len(baseline) == 200
    cols = list(baseline[0])
    archived = (PACKAGE_ROOT / 'data/sensitivity/historical_reference_predictions.csv')
    forbidden = set()
    for path in [archived, *calibration.glob("fresh_predictions_r-*.csv"),
                 *calibration.glob("pilot/fresh_predictions_r-*.csv")]:
        with path.open() as handle:
            forbidden.update(int(x["es"]) for x in relocated_dict_reader(handle))
    W = np.load(external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/communications medicine review/item2_renewal/train_dgp_experiment_metapop/data/W_avg.npy')).astype(float)
    pop = np.loadtxt((PACKAGE_ROOT / 'data/common/pop_new.csv'))
    rt = np.loadtxt((PACKAGE_ROOT / "data/inputs/original/test_nrr_output_pop/infered_Rtx") / f"Rt_array_r-{r}_{R.ES_MAP[r]}.csv")
    ptx = float(r) / (float(r) + rt)
    di0, dp0 = R.F.precompute_dest(W)
    # The new loader must reproduce the exact existing baseline predictions.
    ref = baseline[0]
    A = R.F.simulate(60, len(pop), R.P.BASE_LOCS, R.P.BASE_SIZES.astype(int), float(r),
                      ptx, pop, (3,1,5,1), di0, dp0, int(ref["es"]))
    gate = R.predict(A, state)
    assert abs(gate["mu"]-float(ref["mu"])) < 1e-10
    assert abs(gate["sd_wis_adaptive"]-float(ref["sd_wis_adaptive"])) < 1e-10
    outfile = out / f"fresh_predictions_r-{r}.csv"
    if outfile.exists():
        with outfile.open() as handle:
            rows = list(relocated_dict_reader(handle))
        assert rows[:200] == baseline
    else:
        rows = list(baseline)
        R.write_csv(outfile, rows)
    used = {int(x["es"]) for x in rows}
    configs = [(axis, sigma) for axis in ("size", "split", "migrate", "migstruct")
               for sigma in (.1,.25,.5)]
    for axis, sigma in configs:
        previous = [x for x in rows if x["axis"] == axis and float(x["sigma"]) == sigma]
        if previous:
            assert len(previous) == reps, (r,axis,sigma,len(previous))
            continue
        key = f"wis-frozen-perturbation-repeat|{eval_tag}|{r}|{axis}|{sigma:.4f}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],"little"))
        cell_start = time.monotonic()
        for rep in range(reps):
            sizes, di, dp = R.P.BASE_SIZES.astype(int), di0, dp0
            if axis == "size":
                sizes, _ = R.P.perturb_seed_size(R.P.BASE_SIZES,sigma,rng,mean_centered=True)
            elif axis == "split":
                sizes, _ = R.P.perturb_seed_split(R.P.BASE_SIZES,sigma,rng,mean_centered=True)
            else:
                fn = R.P.perturb_migration_rate if axis == "migrate" else R.P.perturb_migration_struct
                wp, _ = fn(W,sigma,rng,mean_centered=True)
                di, dp = R.F.precompute_dest(wp)
            es = int(rng.integers(10**8,2**31-1))
            while es in forbidden or es in used:
                es = int(rng.integers(10**8,2**31-1))
            used.add(es)
            A = R.F.simulate(60,len(pop),R.P.BASE_LOCS,sizes,float(r),ptx,pop,(3,1,5,1),di,dp,es)
            pred = R.predict(A,state)
            row = dict(axis=axis,sigma=sigma,r_true=float(r),rep=rep,es=es,xsum=int(A.sum()),**pred)
            assert list(row) == cols
            rows.append(row)
        R.write_csv(outfile,rows)
        R.log(f"r={r} {axis} sigma={sigma}: {reps} new outbreaks, {time.monotonic()-cell_start:.1f}s")
    counts = Counter((x["axis"],float(x["sigma"])) for x in rows)
    assert len(counts)==13 and all(n==reps for key,n in counts.items() if key[0]!="baseline")
    R.log(f"r={r}: completed {len(rows)} outbreaks in {time.monotonic()-start:.1f}s")
    del state
    gc.collect()
    return dict(r=r,n_outbreaks=len(rows),seconds=time.monotonic()-start)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibration-dir",type=Path,default=(PACKAGE_ROOT / 'data/sensitivity/wis_calibration'))
    parser.add_argument("--out",type=Path,default=(PACKAGE_ROOT / 'generated/sensitivity_rerun'))
    parser.add_argument("--reps",type=int,default=200)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--eval-tag",default="repeat-v1")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    weights=list(args.calibration_dir.glob("wis_*_r-*.pt"))
    before={str(p):sha(p) for p in weights}
    config=dict(calibration_dir=str(args.calibration_dir.resolve()),out=str(args.out.resolve()),
        perturb_reps=args.reps,baseline_reps=200,workers=args.workers,eval_tag=args.eval_tag,
        baseline_reused=True,fitting_performed=False,checkpoint_sha256=before,
        sigmas=[.1,.25,.5],rs=R.R_SET)
    (args.out / "run_config.json").write_text(json.dumps(config,indent=2))
    complete=[]
    context=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as pool:
        jobs=[pool.submit(run_r,r,str(args.calibration_dir),str(args.out),args.reps,args.eval_tag)
              for r in ("0.1","0.3","0.6","1.0","0.025","0.06","2.0")]
        for job in as_completed(jobs):
            complete.append(job.result())
            (args.out / "completion.json").write_text(json.dumps(complete,indent=2))
    assert before=={str(p):sha(p) for p in weights},"Calibration checkpoints changed"
    (args.out / "frozen_checkpoint_check.json").write_text(json.dumps(
        dict(all_unchanged=True,sha256=before),indent=2))
    R.log(f"All {len(complete)} r values complete; WIS checkpoints unchanged")


if __name__=="__main__":
    main()
