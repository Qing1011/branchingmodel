"""
dataio.py — load a per-r training set (dataset_49.pt) and prepare it for the BLL-GNN.

Each `gnn_inference_Rtx/r-<r_obs>/dataset_49.pt` is a list[Data] of 6300 graphs:
  21 dispersion values (log r from log(0.025) to log(20)) x 300 realisations each.
  x        : [3142 nodes, 49 days] RAW incidence over the window [10:59]  -> we log1p it
  y        : [1,1] = log(dispersion)  (the target to learn)
  edge_*   : the shared mobility graph (identical across all graphs)

The graphs are stored in contiguous 300-blocks per dispersion but the BLOCK ORDER is
scrambled, so we recover (dispersion, seed) from the labels themselves: the k-th graph
carrying a given y-label is realisation `seed = k` (es-order within a block).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, numpy as np, torch

# Root holding the per-r training grids. Override on the cluster, e.g.
#   export DATA_ROOT=/insomnia001/depts/msph/users/qy2290/Rtx_nrr_pop/gnn_inference_data
DATA_ROOT = os.environ.get(
    "DATA_ROOT", str(external_path('/Volumes/T7/Branching_data/branching_Rtx_simulation/gnn_inference_Rtx')))


def get_device(pref=None):
    """cuda > mps > cpu, or honour $DEV / explicit pref."""
    pref = pref or os.environ.get("DEV")
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_dataset(r_obs, log1p=False, subdir=None):
    """Return (graphs, disp, seed). subdir overrides the default 'r-<r>' grid dir
    (cluster uses 'r-<r>_<es>'). NOTE: default log1p=False — the manuscript feeds RAW counts."""
    dirn = subdir if subdir else f"r-{r_obs}"
    path = f"{DATA_ROOT}/{dirn}/dataset_49.pt"
    graphs = torch.load(path, weights_only=False)
    ylog = np.array([float(g.y.view(-1)[0]) for g in graphs])
    disp = np.exp(ylog)
    # seed = running count of how many times this (rounded) label has been seen so far
    seed = np.zeros(len(graphs), dtype=int)
    counter = {}
    for i, v in enumerate(np.round(ylog, 4)):
        seed[i] = counter.get(v, 0)
        counter[v] = seed[i] + 1
    if log1p:
        for g in graphs:
            g.x = torch.log1p(g.x)
    return graphs, disp, seed


def grid_values(disp):
    """The 21 unique dispersion values, ascending."""
    return np.array(sorted(np.unique(np.round(disp, 6))))


def nearest_grid(disp, target):
    """Grid dispersion value closest to `target` in log space."""
    gv = grid_values(disp)
    return gv[np.argmin(np.abs(np.log(gv) - np.log(target)))]
