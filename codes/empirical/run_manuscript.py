#!/usr/bin/env python3
"""Finish the authorized empirical WIS run as fresh simulations become available."""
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

import prepare_manuscript as P
import joint_wis as W


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    phases=run/"phases"
    phases.mkdir(exist_ok=True)

    def mark(name, **detail):
        path=phases/f"{name}.json"
        if path.exists():
            previous=relocated_json_loads(path.read_text())
            for key,value in detail.items():
                if key in previous and previous[key]!=value:
                    raise ValueError(f"existing phase metadata differs: {name}.{key}")
            return
        W.write_json(path, dict(phase=name, **detail))
        print(name, json.dumps(detail), flush=True)

    def wait_for(role):
        start=time.monotonic()
        while True:
            count=len(list((run/"data"/role).glob("NewInf_*.npy.gz")))
            if count==2000:
                mark(f"{role}_simulations_ready", n=count)
                return
            if time.monotonic()-start>7200:
                raise TimeoutError(f"{role}: only {count}/2000 simulations ready after two hours")
            time.sleep(5)

    env=dict(os.environ, R_LO=".025",R_HI="20",R_LO2=".025",R_HI2="20",
             OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    live_logs=Path(tempfile.mkdtemp(prefix="realworld-wis-logs-"))
    (run/"logs").mkdir(exist_ok=True)

    def command(name, arguments, outputs):
        exists=[path.exists() for path in outputs]
        if all(exists):
            mark(name+"_completed",output_sha256={str(p.relative_to(run)):W.sha256(p) for p in outputs})
            print(f"{name}: reusing completed outputs",flush=True)
            return
        if any(exists):
            raise RuntimeError(f"{name} has incomplete outputs; inspect before retrying")
        mark(name+"_started")
        # Holding an append handle open in OneDrive can time out after the file
        # provider starts syncing it. Keep live logs in local temporary storage
        # and publish a complete immutable copy after each child exits.
        with (live_logs/f"{name}.log").open("w") as log:
            child=subprocess.Popen([sys.executable]+list(map(str,arguments)),cwd=P.ROOT,env=env,
                                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in child.stdout:
                log.write(line);log.flush()
                print(line,end="",flush=True)
            returncode=child.wait()
        published=run/"logs"/f"{name}_{os.getpid()}.log"
        W.write_new(published,(live_logs/f"{name}.log").read_bytes())
        if returncode!=0:
            raise RuntimeError(f"{name} failed; see {published}")
        mark(name+"_completed",output_sha256={str(p.relative_to(run)):W.sha256(p) for p in outputs})

    P.configure()
    env.update(A_T_PT=str(P.MOBILITY), PEI_ROOT=str(P.INPUTS), PEI_DATA=str(P.ROOT/"data"), PEI_WINDOW_START="2020-02-23")
    verification=relocated_json_loads((run/"manuscript_predictor_check.json").read_text())
    if not verification["passed"]:
        raise ValueError("manuscript predictor verification has not passed")
    head=run/"head/frozen_head.json"
    if not head.exists():
        raise FileNotFoundError("freeze the predictor before starting the remaining pipeline")
    if verification["head_sha256"] != W.sha256(head):
        raise ValueError("predictor changed after manuscript verification")
    mark("pipeline_started",head_sha256=W.sha256(head))
    wait_for("calibration")
    if not (run/"simulation_manifest_calibration.json").exists():
        P.assemble(run, ("calibration",))
    base=[P.TR/"eval_two_phase.py","--ckpt",P.CHECKPOINT,"--A-pt",P.MOBILITY,
          "--device","mps","--amp-bfloat16","--torch-threads","4","--wis-head",head]
    command("calibration_export",base+["--wis-calibration-pt",run/"data/calibration.pt",
        "--wis-source-manifest",run/"simulation_manifest_calibration.json",
        "--wis-export-dir",run/"calibration","--out-name","empirical_calibration_export"],
        [run/"calibration/calibration.npz",run/"calibration/empirical_calibration_export.json"])
    command("wis_fit",[(PACKAGE_ROOT / 'codes/empirical/run_manuscript.py').with_name("run.py"),"fit",
        "--calibration",run/"calibration/calibration.npz","--out",run/"calibrator.json"],
        [run/"calibrator.json"])
    freeze=run/"calibration_freeze.json"
    expected=dict(head_sha256=W.sha256(head), calibrator_sha256=W.sha256(run/"calibrator.json"),
                  calibration_bundle_sha256=W.sha256(run/"calibration/calibration.npz"),
                  recorded_before_independent_test_prediction=True)
    if freeze.exists():
        if relocated_json_loads(freeze.read_text())!=expected:
            raise ValueError("calibration artifacts changed after freezing")
    else:
        W.write_json(freeze,expected)
    wait_for("test")
    if not (run/"simulation_manifest.json").exists():
        P.assemble(run)
    command("independent_test",base+["--wis-calibrator",run/"calibrator.json",
        "--test-pt",run/"data/test.pt","--wis-source-manifest",run/"simulation_manifest.json",
        "--wis-export-dir",run/"evaluation","--out-name","empirical_wis_test"],
        [run/"evaluation/test.npz",run/"evaluation/empirical_wis_test.json",
         run/"evaluation/empirical_wis_test_independent_test.json"])
    report=run/"evaluation/empirical_wis_test_independent_test.json"
    command("real_inference",base+["--wis-calibrator",run/"calibrator.json",
        "--wis-test-report",report,"--real-jhu","--wis-export-dir",run/"real",
        "--out-name","empirical_wis_real"],
        [run/"real/real.npz",run/"real/empirical_wis_real.json"])
    mark("pipeline_completed",calibrator_sha256=W.sha256(run/"calibrator.json"),
         test_report_sha256=W.sha256(report),
         real_result_sha256=W.sha256(run/"real/empirical_wis_real.json"))


if __name__=="__main__":
    main()
