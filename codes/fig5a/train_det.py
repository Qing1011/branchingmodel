#!/usr/bin/env python3
"""
train_det.py <r_obs> — train the deterministic GNN encoder (stage 1 of the BLL-GNN),
with BEST-CHECKPOINT saving. Uncertainty is added afterwards by posthoc_laplace.py.

FINALISED CONFIG (defaults below, matched to the manuscript except norm):
  RAW node features (LOG1P=0), dropout 0.5, N_TRAIN=240, BatchNorm, Adam, best-val ckpt.
Deterministic MSE training (no ELBO sampling) fixes the earlier divergence, and we keep
the weights from the epoch with the lowest val MSE, not the last epoch.

Cluster: set DATA_ROOT, MODEL_DIR, DEV=cuda, and SUBDIR (grid dir, e.g. r-<r>_<es>).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, time, copy, numpy as np, torch
from torch_geometric.loader import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnn_det import GNNDet
import dataio

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODEL_DIR", str(PACKAGE_ROOT / "generated/training/fig5a")); os.makedirs(MODELS, exist_ok=True)
DEV = dataio.get_device()
NORM = os.environ.get("NORM", "batch")
N_TRAIN  = int(os.environ.get("N_TRAIN", "240"))   # MS-matched (was 120 in exploration)
EPOCHS   = int(os.environ.get("EPOCHS", "100"))    # hard cap; early stopping usually ends sooner
PATIENCE = int(os.environ.get("PATIENCE", "25"))   # stop after this many epochs w/o val improvement
BATCH    = int(os.environ.get("BATCH", "32"))
LR       = float(os.environ.get("LR", "1e-3"))     # MS value (best in the r-0.6 controlled test)
WD       = 1e-4
SEED    = int(os.environ.get("SEED", "123"))      # vary across ensemble members
TAG     = os.environ.get("TAG", "")               # filename suffix for ensemble members
DROPOUT = float(os.environ.get("DROPOUT", "0.5")) # MS value
LOG1P   = os.environ.get("LOG1P", "1") == "1"     # log1p: magnitude-robust for OOD-scale tobeinfered
                                                   # realisations (raw misses high-r single points)
SUBDIR  = os.environ.get("SUBDIR", "")            # grid dir override (cluster: r-<r>_<es>)


@torch.no_grad()
def val_mse(model, loader):
    model.eval(); se = n = 0
    for data in loader:
        data = data.to(DEV)
        pred = model(data).view(-1)
        se += ((pred - data.y.view(-1)) ** 2).sum().item(); n += data.num_graphs
    return se / max(1, n)


def main():
    r_obs = sys.argv[1]
    np.random.seed(SEED); torch.manual_seed(SEED)
    t0 = time.time()
    graphs, disp, seed = dataio.load_dataset(r_obs, log1p=LOG1P, subdir=SUBDIR or None)
    print(f"[r-{r_obs}] dev={DEV} loaded {len(graphs)} (log1p={LOG1P}, subdir={SUBDIR or f'r-{r_obs}'}) "
          f"in {time.time()-t0:.0f}s", flush=True)

    tr = [graphs[i] for i in np.where(seed < N_TRAIN)[0]]
    va = [graphs[i] for i in np.where((seed >= 240) & (seed < 270))[0]]
    trl = DataLoader(tr, batch_size=BATCH, shuffle=True)
    val = DataLoader(va, batch_size=64)
    print(f"[r-{r_obs}] train {len(tr)} val {len(va)}", flush=True)

    model = GNNDet(49, 128, norm=NORM, dropout=DROPOUT).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    crit = torch.nn.MSELoss()

    best_vm, best_state, best_ep = float("inf"), None, -1
    for ep in range(EPOCHS):
        model.train(); tot = nb = 0
        for data in trl:
            data = data.to(DEV); opt.zero_grad()
            loss = crit(model(data).view(-1), data.y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); nb += 1
        vm = val_mse(model, val); sch.step(vm)
        if vm < best_vm:
            best_vm, best_state, best_ep = vm, copy.deepcopy(model.state_dict()), ep
        if ep % 5 == 0 or ep == EPOCHS - 1:
            print(f"[r-{r_obs}] ep {ep:3d} loss {tot/nb:.3f} valMSE {vm:.3f} "
                  f"best {best_vm:.3f}@{best_ep} lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        if ep - best_ep >= PATIENCE:            # early stopping (best ckpt already saved)
            print(f"[r-{r_obs}] early stop at ep {ep} (no val improvement for {PATIENCE} epochs)", flush=True)
            break

    model.load_state_dict(best_state)
    suffix = ("" if NORM == "batch" else f"_{NORM}") + TAG
    torch.save(best_state, os.path.join(MODELS, f"det_r-{r_obs}{suffix}.pt"))
    print(f"[r-{r_obs}] norm={NORM} seed={SEED} tag='{TAG}' saved BEST (val {best_vm:.3f} @ ep {best_ep}) "
          f"in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
