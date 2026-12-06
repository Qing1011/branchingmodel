#!/usr/bin/env python3
"""Recover and reproduce the manuscript headline empirical DGP; generate fresh WIS ensembles.

Reads historical data from T7. Every new output is written inside the workspace.
Generation must reproduce historical outbreaks before fresh seeds can be used.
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
import sys
import time

import numpy as np
import torch

ROOT = PACKAGE_ROOT
TR = (PACKAGE_ROOT / 'codes/empirical')
PEI = (PACKAGE_ROOT / 'data/empirical_inputs')
sys.path[:0] = [str((PACKAGE_ROOT / 'codes/empirical')), str((PACKAGE_ROOT / 'codes/empirical')), str((PACKAGE_ROOT / 'data/empirical_inputs'))]
import joint_wis as W
import wis_workflow as WW
import impmodel as IL

HIST = external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20')
MOBILITY = external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt')
CHECKPOINT = (PACKAGE_ROOT / 'data/baseline/checkpoints/empirical/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')
OLD_CHECKPOINT = external_path('/Volumes/T7/Branching_data/real_simulation/training_rebuild_2/models/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')
INPUTS = (PACKAGE_ROOT / 'data/empirical_inputs')
RT = (PACKAGE_ROOT / 'data/empirical_inputs/Rt_SenGI.csv')
GI = (PACKAGE_ROOT / 'data/empirical_inputs/GI_SenSEIR_pmf.csv')
SEEDC = (PACKAGE_ROOT / 'data/empirical_inputs/jhu_first_threshold2_start_2020-01-23/Seedc_JHU_SenStyle_2020.npy')
CONTEXT = None


def configure():
    os.environ.update(A_T_PT=str(external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt')), PEI_ROOT=str((PACKAGE_ROOT / 'data/empirical_inputs')), PEI_DATA=str((PACKAGE_ROOT / 'data/common')),
                      PEI_WINDOW_START="2020-02-23")
    if IL.WINDOW_START != "2020-02-23":
        # WINDOW_START is a string in the selected simulator.
        if str(IL.WINDOW_START)[:10] != "2020-02-23":
            raise ValueError("simulator calendar anchor differs from historical run")


def context():
    configure()
    config = relocated_json_loads((external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20/jhu56_train/dgp_config.json')).read_text())
    assert config["seedc_scale"] == .2348 and config["mobility_tau"] == 0
    assert config["seedc_start"] == "2020-01-13" and config["source_mode"] == "none"
    assert config["fixed_nuisance"]["alpha"] == .12
    assert config["dgp_contract"] == dict(rt_timing="instantaneous_child_infection_day_v1",
        mobility_timing="child_infection_day_v1", dispersion_timing="parent_cohort_day_v1")
    data = IL.load_all(T_window=56)
    pw, pb = IL.build_mobility(0, data["pop"], verbose=True, T_window=56)
    seedc = np.load((PACKAGE_ROOT / 'data/empirical_inputs/jhu_first_threshold2_start_2020-01-23/Seedc_JHU_SenStyle_2020.npy'))
    schedule = np.zeros((3142, 70))
    offset = int((np.datetime64("2020-02-23")-np.datetime64("2020-01-13"))/np.timedelta64(1, "D"))
    for ti in range(70):
        day = offset + ti - 14
        if 0 <= day < seedc.shape[1]:
            schedule[:, ti] = .2348 * seedc[:, day]
    return dict(data=data, pw=pw, pb=pb, schedule=schedule,
                rt=np.loadtxt((PACKAGE_ROOT / 'data/empirical_inputs/Rt_SenGI.csv')), pmf=np.loadtxt((PACKAGE_ROOT / 'data/empirical_inputs/GI_SenSEIR_pmf.csv'), delimiter=",", skiprows=1)[:, 1],
                weights=IL.make_import_weights(data["pop"], 1))


def simulate(r_pre, r_post, seed):
    c = CONTEXT
    d = c["data"]
    full = IL.simulate(r_pre, 14, 0, 0, .175, c["pw"], c["pb"], c["weights"], d["pop"],
        c["rt"], d["seed3"], d["idx"], np.random.default_rng(seed), mu_imp=0,
        T_window=56, r_post=r_post, tau=21, tau_imp=21, half_life=13.5,
        post_import_scale=1., gi_pmf=c["pmf"], seed_schedule=c["schedule"],
        seed_schedule_stochastic=True, source_seed=np.zeros(3142), dest_mode="per_offspring")
    return np.pad(full, ((0, 0), (7, 0)))


def pilot(run):
    global CONTEXT
    if W.sha256((PACKAGE_ROOT / 'data/baseline/checkpoints/empirical/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')) != W.sha256(external_path('/Volumes/T7/Branching_data/real_simulation/training_rebuild_2/models/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')):
        raise ValueError("local and archived checkpoints differ")
    CONTEXT = context()
    rng = np.random.default_rng(7)
    a = np.exp(rng.uniform(np.log(.025), np.log(20), 6300))
    b = np.exp(rng.uniform(np.log(.025), np.log(20), 6300))
    labels = list(relocated_dict_reader((external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20/jhu56_train/labels.csv')).open()))
    assert len(labels) == 6300
    for row in labels:
        i = int(row["idx"])
        assert np.isclose(float(row["r"]), a[i], rtol=5e-6)
        assert np.isclose(float(row["r_post"]), b[i], rtol=5e-6)
    checks = []
    for i in (0, 1, 6299):
        t = time.monotonic()
        arr = simulate(a[i], b[i], 1000+i)
        with gzip.open(external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20')/f"jhu56_train/NewInf_{i}.npy.gz", "rb") as f:
            original = np.load(f)
        check = dict(index=i, seed=1000+i, equal=bool(np.array_equal(arr, original)),
                     max_absolute_difference=float(np.max(abs(arr-original))),
                     seconds=time.monotonic()-t, total_infections=float(arr.sum()))
        checks.append(check)
        print(json.dumps(check), flush=True)
    report = dict(all_equal=all(x["equal"] for x in checks), checks=checks,
                  original_r_seed=7, original_es0=1000,
                  checkpoint_sha256=W.sha256((PACKAGE_ROOT / 'data/baseline/checkpoints/empirical/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')),
                  historical_config_sha256=W.sha256(external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20/jhu56_train/dgp_config.json')),
                  simulator_sha256=W.sha256(IL.__file__))
    W.write_json(run/"simulator_replay_pilot.json", report)
    if not report["all_equal"]:
        raise ValueError("historical simulator reproduction failed; do not generate calibration data")


def generate_one(task):
    role, idx, a, b, seed, directory = task
    path = Path(directory) / f"NewInf_{idx}.npy.gz"
    if path.exists():
        with gzip.open(path, "rb") as f:
            arr = np.load(f)
        if arr.shape != (3142, 77) or not np.isfinite(arr).all():
            raise ValueError(f"invalid existing simulation {path}")
    else:
        arr = simulate(a, b, seed).astype(np.float32)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            np.save(f, arr)
        os.replace(tmp, path)
    return dict(role=role, index=idx, seed=seed, total=float(arr.sum()), sha256=W.sha256(path))


def generate(run, workers):
    global CONTEXT
    report = relocated_json_loads((run/"simulator_replay_pilot.json").read_text())
    if not report["all_equal"] or report["simulator_sha256"] != W.sha256(IL.__file__):
        raise ValueError("need a successful replay under the current simulator")
    CONTEXT = context()
    cfg = torch.load((PACKAGE_ROOT / 'data/baseline/checkpoints/empirical/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt'), map_location="cpu", weights_only=False)["config"]
    tasks, allocation = [], {}
    for role, seed_base in (("calibration", 300000000), ("test", 400000000)):
        directory = run / "data" / role
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for a in cfg["r_prior"]["r_test"]:
            for b in cfg["r_prior2"]["r_test"]:
                for rep in range(20):
                    i = len(rows)
                    rows.append(dict(index=i, r_pre=a, r_post=b, replicate=rep, seed=seed_base+i))
                    tasks.append((role, i, a, b, seed_base+i, str(directory)))
        allocation[role] = rows
    allocation_path = run/"allocation.json"
    if allocation_path.exists():
        if relocated_json_loads(allocation_path.read_text()) != allocation:
            raise ValueError("existing simulation allocation differs")
    else:
        W.write_json(allocation_path, allocation)
    start = time.monotonic()
    results = []
    (run/"progress").mkdir(exist_ok=True)
    # The parent has one CPU thread, no active GPU, and an immutable NumPy
    # context. Fork shares the large mobility CDFs instead of copying per worker.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(generate_one, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                results.append(future.result())
            except BaseException as exc:
                print(f"GENERATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                for pending in futures:
                    pending.cancel()
                raise
            if i % 20 == 0 or i == len(tasks):
                elapsed = time.monotonic()-start
                progress = dict(completed=i, total=len(tasks), seconds=elapsed,
                                remaining_minutes=elapsed/max(i, 1)*(len(tasks)-i)/60)
                W.write_json(run/"progress"/f"generation_{os.getpid()}_{i:04d}.json", progress)
                print(json.dumps(progress), flush=True)
    W.write_json(run/"simulation_outputs.json", sorted(results, key=lambda r:(r["role"],r["index"])))


def assemble(run, roles=("calibration", "test")):
    from torch_geometric.data import Data
    allocation = relocated_json_loads((run/"allocation.json").read_text())
    sources = dict(checkpoint=WW.source((PACKAGE_ROOT / 'data/baseline/checkpoints/empirical/det_tv_jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20.pt')), mobility=WW.source(external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt')),
                   training=WW.source(external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20/simulation_real_jhu56_train.pt')))
    original_cfg = relocated_json_loads((external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim/sim_out_seedc_x2348_m10_tau0_r20/jhu56_train/dgp_config.json')).read_text())
    contract = dict(original_cfg["dgp_contract"], window_start="2020-02-23", t_window=56,
                    tau_r=21, mobility_sha256=sources["mobility"]["sha256"],
                    rt_sha256=W.sha256((PACKAGE_ROOT / 'data/empirical_inputs/Rt_SenGI.csv')), generation_pmf_sha256=W.sha256((PACKAGE_ROOT / 'data/empirical_inputs/GI_SenSEIR_pmf.csv')),
                    seeding=dict(file_sha256=W.sha256((PACKAGE_ROOT / 'data/empirical_inputs/jhu_first_threshold2_start_2020-01-23/Seedc_JHU_SenStyle_2020.npy')), scale=.2348, start="2020-01-13",
                                 stochastic=True, power=1, source_mode="none", source_scale=0),
                    importation=dict(M=0, S=0, tau_imp=21, half_life=13.5, post_scale=1),
                    nuisances=original_cfg["fixed_nuisance"], destination_mode="per_offspring",
                    population_sha256=W.sha256((PACKAGE_ROOT / 'data/empirical_inputs/pop_new.csv')),
                    simulator_sha256=W.sha256(IL.__file__))
    manifest = dict(schema=WW.MANIFEST_SCHEMA, sources=sources, datasets={})
    manifest["datasets"]["training"] = dict(sha256=sources["training"]["sha256"],
        simulation_contract=contract, simulation_seeds=list(range(1000,7300)), previously_inspected=True)
    for role in roles:
        path = run/"data"/f"{role}.pt"
        if not path.exists():
            rows = []
            for row in allocation[role]:
                with gzip.open(run/"data"/role/f"NewInf_{row['index']}.npy.gz", "rb") as f:
                    arr = np.load(f)
                rows.append(Data(x=torch.from_numpy(arr),
                    y=torch.log(torch.tensor([row["r_pre"],row["r_post"]], dtype=torch.float32)),
                    alpha=torch.tensor([.12], dtype=torch.float32)))
            tmp=path.with_suffix(".tmp")
            torch.save(rows, tmp)
            os.replace(tmp, path)
            del rows
        manifest["datasets"][role] = dict(sha256=W.sha256(path), simulation_contract=contract,
            simulation_seeds=[r["seed"] for r in allocation[role]], previously_inspected=False)
    name = "simulation_manifest.json" if len(roles) == 2 else f"simulation_manifest_{roles[0]}.json"
    W.write_json(run/name, manifest)
    print("Verified fresh datasets assembled and manifest saved", flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "generate", "assemble"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--role", choices=("both", "calibration"), default="both")
    args=parser.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    configure()
    if args.stage=="pilot": pilot(args.run)
    elif args.stage=="generate": generate(args.run,args.workers)
    else: assemble(args.run, ("calibration",) if args.role == "calibration" else ("calibration", "test"))


if __name__ == "__main__":
    main()
