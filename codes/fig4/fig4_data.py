"""fig4_data.py - load a fixed-R0 training grid for the Fig. 4 rebuild.

The fixed-R0 grids (R0 = 1.5, 2.5, 5.5) live on the T7 drive as ``dataset_50.pt``:
6,300 graphs = 21 dispersion values x 300 realisations, stored in contiguous 300-blocks,
node features = daily new infections on days 10-59 (50 columns). The current BLL-GNN
pipeline (fig5a_clean_build) uses days 10-58, i.e. the first 49 columns, log1p-transformed.
This module reproduces that convention and recovers the realisation index ("seed") from
the block order exactly as ``fig5a_clean_build/dataio.py`` does.

Split by realisation index:
  train 0-179 | validation 180-239 (early stopping + temperature) | test 240-299 (scored)
This is the 60/20/20 split of the original submission, now stratified by r and by simulation
index instead of random. The 60 test realisations per r match the Fig. 4 caption ("60
out-of-sample independent realizations") and are never used for training, model selection
or calibration.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import logging
import os
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

torch.serialization.add_safe_globals([Data])
LOG = logging.getLogger("fig4")

T7_ROOT = Path(os.environ.get("FIG4_DATA_ROOT", str(external_path('/Volumes/T7/Branching_data/branching_R0'))))
GRID_DIR = {"1.5": "gnn_regression_1d5", "2.5": "gnn_regression_2d5", "5.5": "gnn_regression_5d5"}
T_LEN = 49
N_TRAIN, VAL_LO, VAL_HI, TEST_HI = 180, 180, 240, 300


def grid_path(r0: str) -> Path:
    """Path of the dataset_50.pt grid for a given R0 string ('1.5', '2.5', '5.5')."""
    return T7_ROOT / GRID_DIR[r0] / "including_large_r" / "dataset_50.pt"


def get_device() -> str:
    """cuda > mps > cpu, or honour $DEV."""
    if os.environ.get("DEV"):
        return os.environ["DEV"]
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_grid(r0: str, log1p: bool = True):
    """Return (graphs, disp, seed) for one R0 grid, windowed to 49 days.

    graphs : list[Data] with x = log1p(daily infections, days 10-58), y = log r
    disp   : true dispersion per graph
    seed   : realisation index 0..299 within each dispersion block
    """
    path = grid_path(r0)
    LOG.info("loading %s", path)
    graphs = torch.load(path, weights_only=False)
    ylog = np.array([float(g.y.view(-1)[0]) for g in graphs])
    seed = np.zeros(len(graphs), dtype=int)
    counter = {}
    for i, v in enumerate(np.round(ylog, 4)):
        seed[i] = counter.get(v, 0)
        counter[v] = seed[i] + 1
    for g in graphs:
        x = g.x[:, :T_LEN].float()
        g.x = torch.log1p(x) if log1p else x
    disp = np.exp(ylog)
    LOG.info("R0=%s: %d graphs, %d dispersion values, %d realisations each, window %d days, log1p=%s",
             r0, len(graphs), len(counter), max(seed) + 1, T_LEN, log1p)
    assert len(counter) == 21 and max(seed) == 299, "unexpected grid layout"
    return graphs, disp, seed


def split_indices(seed: np.ndarray):
    """Index arrays for the train / validation / test realisations."""
    tr = np.where(seed < N_TRAIN)[0]
    va = np.where((seed >= VAL_LO) & (seed < VAL_HI))[0]
    te = np.where((seed >= VAL_HI) & (seed < TEST_HI))[0]
    return tr, va, te
