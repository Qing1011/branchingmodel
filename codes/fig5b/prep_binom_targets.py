"""
prep_binom_targets.py — for each of the 7 Fig-5a targets (r, es):
  1. load the TRUE target NewInf [3142,60]
  2. apply Binomial(Inf, rho_local) over the FULL [0:60) with a FIXED per-target seed
     -> tobeinfered/branching_r-<r>/NewInf_r-<r>_<es>_binom.npy.gz   (the observed datum)
  3. infer Rt from the binomial national incidence via EpiEstim (parametric_si 5.5/2.5, 7-day
     window) -> tile to (60, 3142) -> infered_Rtx/Rt_array_r-<r>_es_<es>_binom.csv
     (this DRIVES the regenerated Fig-5b grids)

Reproduces the manuscript Rt pipeline (fig5a_rt_shape_check/infer_rtx_999.py + epiestim_infer.R).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, subprocess, gzip
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig5b_loader as L

HERE = os.path.dirname(os.path.abspath(__file__))
RSCRIPT = f"{L.ROOT}/communications medicine review/fig5a_rt_shape_check/epiestim_infer.R"
OUT = f"{L.ROOT}/test_rr_output_pop_sigmoid_binominal"
TOBE = f"{OUT}/tobeinfered"          # binomial targets NewInf_*_binom.npy.gz
RTX = f"{OUT}/infered_Rtx"           # Rt_array_*_binom.csv (convention: infered_Rtx, not tobeinfered)
SRC = f"{L.ROOT}/test_nrr_output_pop/tobeinfered"
NLOC = 3142
BASE_SEED = 20260717
os.makedirs(RTX, exist_ok=True)

# 7 Fig-5a targets (r, es) — identical to fig5a_clean_build
TARGETS = [("0.025", "1"), ("0.06", "999"), ("0.1", "1"), ("0.3", "3019"),
           ("0.6", "999"), ("1.0", "999"), ("2.0", "3009")]

rho = L.load_rho()          # [3142,60]

def epiestim_national(inc):
    """inc: national incidence (60,). Returns daily Rt (60,), day0 filled from day1."""
    tmp_i = f"{HERE}/_inc_tmp.csv"; tmp_o = f"{HERE}/_rt_tmp.csv"
    np.savetxt(tmp_i, inc.reshape(-1, 1), fmt="%.6f", delimiter=",")
    subprocess.run(["Rscript", RSCRIPT, tmp_i, tmp_o], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rt = np.genfromtxt(tmp_o, delimiter=",", skip_header=1,
                       missing_values="NA", filling_values=np.nan).reshape(-1)
    if np.isnan(rt[0]):
        rt[0] = rt[1]
    os.remove(tmp_i); os.remove(tmp_o)
    return rt

print(f"{'target':>12} | {'true_sum':>10} | {'obs_sum':>9} | {'Rt early(3-12)':>14} | files")
print("-" * 78)
for i, (r, es) in enumerate(TARGETS):
    src = f"{SRC}/branching_r-{r}/NewInf_r-{r}_{es}.npy.gz"
    if not os.path.exists(src):
        print(f"{r+'_'+es:>12} | MISSING {src}"); continue
    true = L.load_true(src)                       # [3142,60]
    rng = np.random.default_rng(BASE_SEED + i)    # fixed per-target -> reproducible observed datum
    obs = L.binom_report(true, rho, rng)          # Binomial over full [0:60)

    # (2) save the binomial target
    tdir = f"{TOBE}/branching_r-{r}"; os.makedirs(tdir, exist_ok=True)
    tpath = f"{tdir}/NewInf_r-{r}_{es}_binom.npy.gz"
    with gzip.open(tpath, "wb") as fh:
        np.save(fh, obs)

    # (3) EpiEstim Rt from the binomial national incidence, tiled to counties
    rt = epiestim_national(obs.sum(0))
    Rt_array = np.tile(rt.reshape(-1, 1), (1, NLOC))     # (60, 3142), days x counties
    rpath = f"{RTX}/Rt_array_r-{r}_es_{es}_binom.csv"
    np.savetxt(rpath, Rt_array)

    print(f"{r+'_'+es:>12} | {int(true.sum()):>10} | {int(obs.sum()):>9} | {rt[2:12].mean():14.3f} | "
          f"{os.path.basename(tpath)}, {os.path.basename(rpath)}")

print("-" * 78)
print(f"targets -> {TOBE}/branching_r-<r>/NewInf_r-<r>_<es>_binom.npy.gz")
print(f"Rt      -> {RTX}/Rt_array_r-<r>_es_<es>_binom.csv   (drives the regenerated grids; 60x3142)")
