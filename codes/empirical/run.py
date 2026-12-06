#!/usr/bin/env python3
"""Fit, evaluate, or apply joint WIS to frozen empirical prediction bundles."""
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

ROOT = PACKAGE_ROOT
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/empirical')))
import joint_wis as W


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--calibration", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--epochs", type=int, default=1200)
    fit.add_argument("--patience", type=int, default=120)
    fit.add_argument("--seed", type=int, default=20261201)
    for action, flag in (("evaluate", "--test"), ("apply", "--predictions")):
        p = sub.add_parser(action)
        p.add_argument(flag, required=True, dest="bundle")
        p.add_argument("--calibrator", required=True)
        p.add_argument("--out", required=True)
        if action == "apply":
            p.add_argument("--test-report", required=True)
    args = parser.parse_args()
    if Path(args.out).exists():
        parser.error("output already exists; use a new path to preserve frozen artifacts")
    if args.action == "fit":
        bundle = W.load_bundle(args.calibration)
        value = W.fit_calibrator(bundle, epochs=args.epochs, patience=args.patience, seed=args.seed)
        value["calibration_bundle_sha256"] = W.sha256(args.calibration)
        W.save_calibrator(args.out, value)
        print(json.dumps(dict(selected=value["selected"], n_calibration=value["n_calibration"],
                              out=str(Path(args.out).resolve()))))
    else:
        value = W.load_calibrator(args.calibrator)
        bundle = W.load_bundle(args.bundle)
        if args.action == "evaluate":
            report = W.evaluate(value, bundle)
            report.update(calibrator_sha256=W.sha256(args.calibrator),
                          test_bundle_sha256=W.sha256(args.bundle))
        else:
            W.check_application(value, bundle)
            if bundle["provenance"]["role"] != "real":
                raise ValueError("apply requires a real-record bundle")
            test = relocated_json_loads(Path(args.test_report).read_text())
            if (test.get("calibrator_sha256") != W.sha256(args.calibrator)
                    or test.get("predictor_id") != bundle["provenance"]["predictor_id"]
                    or test.get("independent_test") is not True):
                raise ValueError("test report does not match this frozen calibrator/predictor")
            mu, cov = W.predict(value, bundle["features"], bundle["mu"], bundle["epistemic_cov"])
            report = W.prediction_summary(mu, cov)
            report.update(calibrator_sha256=W.sha256(args.calibrator),
                          test_report_sha256=W.sha256(args.test_report),
                          provenance=bundle["provenance"], limitations=value["limitations"])
        W.write_json(args.out, report)
        print(str(Path(args.out).resolve()))


if __name__ == "__main__":
    main()
