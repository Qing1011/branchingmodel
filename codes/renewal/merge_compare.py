#!/usr/bin/env python3
"""
merge_compare.py — combine the renewal array parts (results/renewal_parts/part_*.csv) with the GNN
predictions into results/compare_boxplot.csv (the format viz_compare_from_csv.py reads).
Runs on the cluster or locally. Env: GNN_PRED (path to gnn_test_predictions.csv).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, csv, glob, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
LEVELS = ["national", "outbreak-cities"]     # all-locations dropped (over-pooled, uninformative)
GNN_PRED = os.environ.get("GNN_PRED", os.path.join(RES, "gnn_test_predictions.csv"))

def main():

    ren = {}
    parts = sorted(glob.glob(os.path.join(RES, "renewal_parts", "part_*.csv")))
    assert parts, "no results/renewal_parts/part_*.csv found — run the renewal array first"
    for pf in parts:
        for row in csv.reader(open(pf)):
            if not row: continue
            ren[row[0]] = (float(row[1]), list(map(float, row[2:])))

    gpred = {}
    for row in relocated_dict_reader(open(GNN_PRED)):
        gpred[row["idx"]] = (float(row["r_hat"]), float(row["lo"]), float(row["hi"]))
    common = [i for i in ren if i in gpred]
    assert common, "no overlapping idx between renewal parts and GNN predictions"
    print(f"[merge] {len(parts)} parts, {len(ren)} renewal rows, {len(gpred)} gnn rows, "
          f"{len(common)} merged", flush=True)

    keys = ["gnn"] + LEVELS
    with open(os.path.join(RES, "compare_boxplot.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true_r"] + [f"{k}_{s}" for k in keys for s in ("med", "lo", "hi")])
        for idx in sorted(common, key=int):
            true_r, rv = ren[idx]; g = gpred[idx]
            w.writerow([true_r, g[0], g[1], g[2]] + rv)

    # summary
    tr = np.array([ren[i][0] for i in sorted(common, key=int)])
    garr = np.array([gpred[i] for i in sorted(common, key=int)])
    rarr = np.array([ren[i][1] for i in sorted(common, key=int)])          # (N,9)
    print(f"\n{'true r':>7} | {'GNN':>15} | " + " | ".join(f"{lv[:9]:>15}" for lv in LEVELS))
    for r in np.unique(tr):
        mk = tr == r
        gc = float(np.mean((garr[mk, 1] <= r) & (r <= garr[mk, 2])))
        cells = [f"med {np.median(garr[mk,0]):6.3f} c{gc:.2f}"]
        for li in range(len(LEVELS)):
            med = np.median(rarr[mk, li*3]); c = float(np.mean((rarr[mk, li*3+1] <= r) & (r <= rarr[mk, li*3+2])))
            cells.append(f"med {med:6.3f} c{c:.2f}")
        print(f"{r:7.3f} | " + " | ".join(cells))
    print("\nwrote results/compare_boxplot.csv  ->  run viz_compare_from_csv.py")

if __name__ == "__main__":
    main()
