"""
grid_gen_binom.py — Stage-0b DGP: regenerate ONE (dispersion s, ensemble es_idx) training
realisation for a Fig-5b target, driven by the BINOMIAL-inferred Rt.

Minimal diff of codes/original_codes/branching_Rx_seeds.py (the authoritative Fig-5a grid
generator). Same DGP: static W_avg mobility, NB(r, p=r/(Rt+r)) offspring, integer susceptible
round, Gamma(3,1)+U*Gamma(5,1) delays, SeedSequence(es_idx), T=60. TWO changes for Fig-5b:
  (1) driving Rt = infered_Rtx/Rt_array_r-<r_obs>_es_<real_idx>_binom.csv   (binomial-reinferred)
  (2) seed from the BINOMIAL target: seed = NewInf_..._binom[:,0] / alpha   (alpha=0.15, as original)
Saves the RAW true E_NewInf (NOT *alpha) — binomial reporting is applied ON-THE-FLY in training
(train_det_binom loader), so the grids stay true-scale and reusable across epochs.

Args (same order as the original):
  s es_idx r_observed real_idx alpha RTX_DIR OBSERVED_DIR OUT_DIR
Requires codes/original_codes/{branching_v_tx.py} importable and W_avg.csv, pop_new.csv on path.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import sys, os, gzip
import numpy as np


REPO = str(PACKAGE_ROOT)
ORIG = os.environ.get("ORIG_CODES", os.path.join(REPO, "src", "branching_model"))
sys.path.insert(0, ORIG)
from branching_v_tx import superspreading_T_Loc_varrying          # authoritative sim
W_PATH = os.environ.get("W_PATH", os.path.join(REPO, "data", "W_avg.csv"))
POP_PATH = os.environ.get("POP_PATH", os.path.join(REPO, "data", "pop_new.csv"))

R_LIST = np.array([20, 10, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.025, 5., 2.5,
                   13.333, 3.333, 1.333, 0.667, 0.286, 0.133, 0.067, 0.033, 0.37, 7.4])
T = 60
Z, Zb, D, Db = 3, 1, 5, 1


def load_gz(fn):
    with gzip.open(fn, "rb") as f:
        return np.load(f, allow_pickle=True)


def main():
    s          = int(sys.argv[1])          # dispersion index into R_LIST (0..20)
    es_idx     = int(sys.argv[2])          # ensemble/seed index (0..299)
    r_observed = float(sys.argv[3])        # target true r
    real_idx   = sys.argv[4]               # target es (string, e.g. 999 / 3009)
    alpha      = float(sys.argv[5])        # seed reporting-rate divisor (original used 0.15)
    RTX_DIR    = sys.argv[6]               # holds Rt_array_r-<r>_es_<es>_binom.csv
    OBS_DIR    = sys.argv[7]               # holds branching_r-<r>/NewInf_r-<r>_<es>_binom.npy.gz
    OUT_DIR    = sys.argv[8]               # base out dir for regenerated grids

    WN  = np.loadtxt(W_PATH)
    pop = np.loadtxt(POP_PATH)
    num_fips = len(pop)

    Rtx = np.loadtxt(os.path.join(RTX_DIR, f"Rt_array_r-{r_observed}_es_{real_idx}_binom.csv"))
    r = float(R_LIST[s])
    Ptx = r / (Rtx + r)


    obs_file = os.path.join(OBS_DIR, f"branching_r-{r_observed}", f"NewInf_r-{r_observed}_{real_idx}_binom.npy.gz")
    g_observed = load_gz(obs_file)
    location_ls = list(np.where(g_observed[:, 0] > 0)[0])
    seed_ls     = list(g_observed[location_ls, 0] / alpha)

    ss = np.random.SeedSequence(es_idx)
    E_NewInf, _ = superspreading_T_Loc_varrying(
        T, num_fips, (location_ls, seed_ls), (r, Ptx), pop, (Z, Zb, D, Db), WN, ss)
    E_NewInf = E_NewInf[:, :T]

    save_dir = os.path.join(OUT_DIR, f"r-{r_observed}_{real_idx}_simulation_res", f"branching_r-{np.round(r,3)}")
    os.makedirs(save_dir, exist_ok=True)
    with gzip.GzipFile(os.path.join(save_dir, f"NewInf_r-{np.round(r,3)}_{es_idx}.npy.gz"), "w") as f:
        np.save(file=f, arr=E_NewInf)        # RAW true infections (binomial applied on-the-fly in training)


if __name__ == "__main__":
    main()
