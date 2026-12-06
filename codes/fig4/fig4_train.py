#!/usr/bin/env python3
"""fig4_train.py <R0> - stage 1 of the Fig. 4 rebuild: train the deterministic encoder.

Identical configuration to ``fig5a_clean_build/train_det.py`` (BatchNorm, dropout 0.5,
log1p inputs, Adam 1e-3 with weight decay 1e-4, ReduceLROnPlateau, gradient clipping 1.0,
batch 32, at most 100 epochs, early stopping after 25 epochs without validation
improvement, best-validation checkpoint). Only the data loader differs (fixed-R0 grid).

Env: SMOKE=1 trains 2 epochs on a subset (pipeline check only); SEED, EPOCHS, PATIENCE.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import copy
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

HERE = (PACKAGE_ROOT / 'codes/fig4')
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/fig4')))
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/fig5a')))
import fig4_data  # noqa: E402
from gnn_det import GNNDet  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("fig4")

MODELS = Path(os.environ.get("MODEL_DIR", (PACKAGE_ROOT / 'data/baseline/generated/training/fig4'))); MODELS.mkdir(parents=True, exist_ok=True)
SMOKE = os.environ.get("SMOKE") == "1"
EPOCHS = 2 if SMOKE else int(os.environ.get("EPOCHS", "100"))
PATIENCE = int(os.environ.get("PATIENCE", "25"))
BATCH, LR, WD, DROPOUT = 32, 1e-3, 1e-4, 0.5
SEED = int(os.environ.get("SEED", "123"))
DEV = fig4_data.get_device()


@torch.no_grad()
def val_mse(model, loader):
    """Mean squared error of log r on a loader."""
    model.eval(); se = n = 0
    for data in loader:
        data = data.to(DEV)
        se += ((model(data).view(-1) - data.y.view(-1)) ** 2).sum().item(); n += data.num_graphs
    return se / max(1, n)


def main():
    r0 = sys.argv[1]
    np.random.seed(SEED); torch.manual_seed(SEED)
    t0 = time.time()
    graphs, disp, seed = fig4_data.load_grid(r0)
    tr_i, va_i, _ = fig4_data.split_indices(seed)
    if SMOKE:
        tr_i, va_i = tr_i[::20], va_i[::5]
    tr = [graphs[i] for i in tr_i]; va = [graphs[i] for i in va_i]
    trl = DataLoader(tr, batch_size=BATCH, shuffle=True); val = DataLoader(va, batch_size=64)
    LOG.info("R0=%s dev=%s train %d val %d smoke=%s", r0, DEV, len(tr), len(va), SMOKE)

    model = GNNDet(fig4_data.T_LEN, 128, norm="batch", dropout=DROPOUT).to(DEV)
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
        LOG.info("R0=%s ep %3d loss %.3f valMSE %.3f best %.3f@%d lr %.1e (%.0fs)",
                 r0, ep, tot / nb, vm, best_vm, best_ep, opt.param_groups[0]["lr"], time.time() - t0)
        if ep - best_ep >= PATIENCE:
            LOG.info("R0=%s early stop at ep %d", r0, ep); break

    out = MODELS / f"det_R0-{r0}{'_smoke' if SMOKE else ''}.pt"
    torch.save(best_state, out)
    LOG.info("R0=%s saved %s (best val %.3f @ ep %d) in %.0fs", r0, out, best_vm, best_ep, time.time() - t0)


if __name__ == "__main__":
    main()
