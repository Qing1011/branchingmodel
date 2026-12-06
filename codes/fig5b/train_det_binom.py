"""
train_det_binom.py — Stage 1 (Fig-5b): train ONE deterministic GCN encoder on a target's cache,
with ON-THE-FLY binomial reporting each epoch. = fig5a_clean_build/train_det.py + the observe layer.

Loads cache_49.pt (TRUE-scale grids), and every epoch draws a fresh observation
    x = log1p( Binomial(x_true, rho[:,10:59]) / 0.15 )
so the encoder learns to read r from the truncated-footprint binomial-reported representation.
Split-by-seed (train 0:240, val 240:270, test 270:300) — leakage-free. Saves det_r-<r_obs>.pt.

Env: CACHE_DIR, MODEL_DIR, RHO_CSV, GNN_CODE (holds gnn_det.py), DEV, N_TRAIN, EPOCHS, PATIENCE,
     LR, RESCALE ; argv: r_observed es
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, time
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data, Batch

GNN_CODE = os.environ.get("GNN_CODE",
    str(PACKAGE_ROOT / "codes/fig5a"))
sys.path.insert(0, GNN_CODE)
from gnn_det import GNNDet                                   # same encoder as Fig-5a

T0, T1 = 10, 59
CACHE_DIR = os.environ.get("CACHE_DIR", str(external_path('/Volumes/T7/Branching_data/branching_Rtx_simulation_pop_rr_siglocal_binormial/Rtx_binom_gnn_data')))
MODEL_DIR = os.environ.get("MODEL_DIR", "./models_binom")
RHO_CSV   = os.environ["RHO_CSV"] if "RHO_CSV" in os.environ else \
    str((PACKAGE_ROOT / "data/baseline/data/fig5b/reporting_rates_sigmoid_local.csv"))    # MUST set on cluster
RESCALE  = float(os.environ.get("RESCALE", "0.15"))
N_TRAIN  = int(os.environ.get("N_TRAIN", "240"))
EPOCHS   = int(os.environ.get("EPOCHS", "100"))
PATIENCE = int(os.environ.get("PATIENCE", "25"))
LR       = float(os.environ.get("LR", "1e-3"))
BATCH    = int(os.environ.get("BATCH", "32"))


def get_dev():
    d = os.environ.get("DEV")
    if d:
        return d
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    r_obs = sys.argv[1]; es = sys.argv[2]
    dev = get_dev(); t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)

    C = torch.load(os.path.join(CACHE_DIR, f"r-{r_obs}_{es}", "cache_49.pt"), weights_only=False)
    X = C["x"].float()                      # [Nsamp, N, 49] TRUE counts
    ylog = C["ylog"].float(); seed = C["seed"].numpy()
    ei, ew = C["edge_index"], C["edge_weight"]
    rho_win = torch.tensor(np.loadtxt(RHO_CSV)[:, T0:T1], dtype=torch.float32)   # [N,49]
    assert rho_win.shape == X.shape[1:], (rho_win.shape, X.shape)
    print(f"[train r={r_obs}] dev={dev} cache x={tuple(X.shape)} rho={tuple(rho_win.shape)}", flush=True)

    def observe(xt):                        # fresh binomial obs -> /0.15 -> log1p
        o = torch.binomial(xt.round().clamp(min=0), rho_win.expand_as(xt))
        return torch.log1p(o / RESCALE)

    tr = np.where(seed < N_TRAIN)[0]
    va = np.where((seed >= N_TRAIN) & (seed < N_TRAIN + 30))[0]
    print(f"[train r={r_obs}] split train={len(tr)} val={len(va)}", flush=True)

    model = GNNDet(49, 128, norm="batch", dropout=0.5).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.MSELoss()

    def run(rows, train):
        model.train(train); tot = 0.0
        order = np.random.permutation(rows) if train else rows
        # observe ONE mini-batch at a time (never materialise the whole set -> avoids OOM)
        for i in range(0, len(order), BATCH):
            br = order[i:i + BATCH]
            xo = observe(X[br])                          # only BATCH samples: [<=BATCH,N,49]
            b = Batch.from_data_list(
                [Data(x=xo[j], edge_index=ei, edge_attr=ew, y=ylog[br[j]].view(1, 1))
                 for j in range(len(br))]).to(dev)
            if train: opt.zero_grad()
            loss = lossf(model(b), b.y)
            if train:
                loss.backward(); opt.step()
            tot += float(loss.item()) * b.num_graphs
        return tot / len(rows)

    best = (1e9, None); bad = 0
    for ep in range(EPOCHS):
        trl = run(tr, True)
        with torch.no_grad(): val = run(va, False)
        if val < best[0] - 1e-4:
            best = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}); bad = 0
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"  ep{ep:03d} train={trl:.3f} val={val:.3f} {'*' if bad == 0 else ''}", flush=True)
        if bad >= PATIENCE:
            print(f"  early stop @ep{ep}", flush=True); break

    model.load_state_dict(best[1])
    out = os.path.join(MODEL_DIR, f"det_r-{r_obs}.pt")
    torch.save(model.state_dict(), out)
    print(f"[train r={r_obs}] best val MSE={best[0]:.3f}  saved {out}  in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
