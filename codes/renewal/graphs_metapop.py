#!/usr/bin/env python3
"""Shared graph utilities: edge_index/edge_weight from mobility W, and file -> Data."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, gzip, csv, numpy as np, torch
from torch_geometric.data import Data

P = str(PACKAGE_ROOT)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
T0, T1 = 10, 59     # feature window [10:59) -> L=49 (matches the manuscript inference)
LOG1P = os.environ.get("LOG1P", "1") == "1"   # log-transform node features (counts span 0..1e5)

def edges():
    W = np.load(os.path.join(DATA, "W_avg.npy"))
    mask = W > 0; np.fill_diagonal(mask, False)
    src, dst = np.where(mask)
    ei = torch.as_tensor(np.vstack([src, dst]), dtype=torch.long)
    ew = torch.as_tensor(W[src, dst].astype(np.float32), dtype=torch.float32)
    return ei, ew

def load_gz(path):
    with gzip.open(path, "rb") as f:
        return np.load(f)

def load_set(name, ei, ew, with_full=False):
    """Return list[Data] (x = window, y = log r) and arrays (true_r, [full series])."""
    d = os.path.join(DATA, name)
    rows = list(relocated_dict_reader(open(os.path.join(d, "labels.csv"))))
    graphs, rs, full = [], [], []
    for row in rows:
        A = load_gz(os.path.join(d, f"NewInf_{row['idx']}.npy.gz"))
        win = A[:, T0:T1].astype(np.float32)
        if LOG1P:
            win = np.log1p(win)
        x = torch.from_numpy(win)
        graphs.append(Data(x=x, edge_index=ei, edge_attr=ew,
                           y=torch.tensor([np.log(float(row["r"]))], dtype=torch.float32)))
        rs.append(float(row["r"]))
        if with_full:
            full.append(A.astype(np.float64))
    return graphs, np.array(rs), (full if with_full else None)
