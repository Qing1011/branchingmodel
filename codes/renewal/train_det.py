#!/usr/bin/env python3
"""
train_det.py — STAGE 1: train the deterministic BLL-GNN encoder on train_B (their-model DGP).
Plain MSE(log r) + weight decay, Adam + ReduceLROnPlateau, early stopping on val MSE.
Saves the BEST-val checkpoint to models/model_B_det.pt. GPU if available (SLURM), else CPU.
Env: EPOCHS(100) PATIENCE(25) BATCH(32) LR(3e-3) WD(1e-5) NORM(batch) VAL_FRAC(0.15).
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
import graphs_metapop as G

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models"); os.makedirs(MODELS, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS   = int(os.environ.get("EPOCHS", "100"))
PATIENCE = int(os.environ.get("PATIENCE", "25"))
BATCH    = int(os.environ.get("BATCH", "32"))
LR       = float(os.environ.get("LR", "3e-3"))
WD       = float(os.environ.get("WD", "1e-5"))
NORM     = os.environ.get("NORM", "batch")
VAL_FRAC = float(os.environ.get("VAL_FRAC", "0.15"))

@torch.no_grad()
def val_mse(model, loader):
    model.eval(); se = n = 0
    for d in loader:
        d = d.to(DEV); p = model(d).view(-1)
        se += ((p - d.y.view(-1)) ** 2).sum().item(); n += d.num_graphs
    return se / max(1, n)

def main():
    torch.manual_seed(123); np.random.seed(123)
    ei, ew = G.edges()
    t0 = time.time(); ds, rs, _ = G.load_set("train_B", ei, ew)
    print(f"[train_det] dev={DEV} loaded {len(ds)} graphs in {time.time()-t0:.0f}s "
          f"var(logr)={np.var(np.log(rs)):.3f}", flush=True)

    g = torch.Generator().manual_seed(0); n = len(ds); nv = int(VAL_FRAC * n)
    perm = torch.randperm(n, generator=g).tolist()
    tr = [ds[i] for i in perm[nv:]]; va = [ds[i] for i in perm[:nv]]
    trl = DataLoader(tr, batch_size=BATCH, shuffle=True); val = DataLoader(va, batch_size=64)

    model = GNNDet(49, 128, norm=NORM).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    lossf = torch.nn.MSELoss()

    best_vm, best_ep, best_state = 1e9, -1, None
    for ep in range(EPOCHS):
        model.train(); tot = nb = 0
        for d in trl:
            d = d.to(DEV); opt.zero_grad()
            loss = lossf(model(d).view(-1), d.y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item(); nb += 1
        vm = val_mse(model, val); sch.step(vm)
        if vm < best_vm:
            best_vm, best_ep = vm, ep; best_state = copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == EPOCHS - 1:
            print(f"[train_det] ep {ep:3d} trainMSE {tot/nb:.3f} valMSE {vm:.3f} "
                  f"best {best_vm:.3f}@{best_ep} lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        if ep - best_ep >= PATIENCE:
            print(f"[train_det] early stop @ ep {ep} (no val improvement for {PATIENCE})", flush=True)
            break

    torch.save(best_state, os.path.join(MODELS, "model_B_det.pt"))
    print(f"[train_det] saved model_B_det.pt (best valMSE {best_vm:.3f}@{best_ep})  "
          f"total {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
