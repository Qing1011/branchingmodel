"""
posthoc_laplace_binom.py — Stage 2 (Fig-5b): post-hoc last-layer Laplace on the frozen
binomial-trained encoder, then score the binomial-reported target -> one Fig-5b point.
= fig5a_clean_build/posthoc_laplace.py adapted to the cache + binomial observation.

Asymmetry to note:
  - GRID features (fit/hold) come from TRUE cache counts -> apply ONE fixed binomial draw (observe).
  - The TARGET is ALREADY binomial-reported (NewInf_..._binom.npy.gz) -> just window/0.15/log1p, NO 2nd draw.

predictive var = 1/beta + phi A^-1 phi ; per-target temperature to 95% coverage on held-out seeds.
Writes single_test/fig5b_r<r_obs>_<es>.csv (same columns as Fig-5a).

Env: CACHE_DIR, MODEL_DIR, OUT_DIR, RHO_CSV, TOBE_ROOT, GNN_CODE, DEV, N_FIT, RESCALE ; argv: r_observed es
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, gzip, time
import numpy as np
import torch
from torch_geometric.data import Data, Batch

GNN_CODE = os.environ.get("GNN_CODE",
    str(PACKAGE_ROOT / "codes/fig5a"))
sys.path.insert(0, GNN_CODE)
from gnn_det import GNNDet

T0, T1 = 10, 59
Z = 1.959963984540054
CACHE_DIR = os.environ.get("CACHE_DIR", str(external_path('/Volumes/T7/Branching_data/branching_Rtx_simulation_pop_rr_siglocal_binormial/Rtx_binom_gnn_data')))
MODEL_DIR = os.environ.get("MODEL_DIR", "./models_binom")
OUT_DIR   = os.environ.get("OUT_DIR", "./single_test")
RHO_CSV   = os.environ.get("RHO_CSV", str((PACKAGE_ROOT / "data/baseline/data/fig5b/reporting_rates_sigmoid_local.csv")))
TOBE_ROOT = os.environ.get("TOBE_ROOT", "./sigmoid_binom/tobeinfered")   # branching_r-<r>/NewInf_..._binom.npy.gz
RESCALE   = float(os.environ.get("RESCALE", "0.15"))
N_FIT     = int(os.environ.get("N_FIT", "240"))
OBS_SEED  = int(os.environ.get("OBS_SEED", "12345"))     # fixes the grid observation draw


def get_dev():
    d = os.environ.get("DEV")
    if d: return d
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def evidence_blr(Phi, y, n_iter=200):
    N, M = Phi.shape; PtP = Phi.T @ Phi; Pty = Phi.T @ y; eig = np.linalg.eigvalsh(PtP)
    al, be = 1e-2, 1.0
    for _ in range(n_iter):
        A = al*np.eye(M) + be*PtP; Ai = np.linalg.inv(A); m = be*Ai@Pty
        g = np.sum((be*eig)/(al+be*eig)); al2 = g/(m@m+1e-12)
        r = y-Phi@m; be2 = (N-g)/(r@r+1e-12)
        if abs(al2-al) < 1e-6*al and abs(be2-be) < 1e-6*be:
            al, be = al2, be2; break
        al, be = al2, be2
    return m, np.linalg.inv(al*np.eye(M)+be*PtP), be


def main():
    r_obs = sys.argv[1]; es = sys.argv[2]
    dev = get_dev(); t0 = time.time(); os.makedirs(OUT_DIR, exist_ok=True)

    C = torch.load(os.path.join(CACHE_DIR, f"r-{r_obs}_{es}", "cache_49.pt"), weights_only=False)
    X = C["x"].float(); ylog = C["ylog"].numpy(); seed = C["seed"].numpy()
    ei, ew = C["edge_index"], C["edge_weight"]
    rho_win = torch.tensor(np.loadtxt(RHO_CSV)[:, T0:T1], dtype=torch.float32)

    model = GNNDet(49, 128, norm="batch", dropout=0.5).to(dev)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"det_r-{r_obs}.pt"), map_location=dev))
    model.eval()

    g = torch.Generator().manual_seed(OBS_SEED)            # fixed grid observation draw
    def observe(xt):
        o = torch.binomial(xt.round().clamp(min=0), rho_win.expand_as(xt), generator=g)
        return torch.log1p(o / RESCALE)

    @torch.no_grad()
    def feats(rows):
        out = []
        for i in range(0, len(rows), 64):                # observe + featurise one mini-batch at a time
            br = rows[i:i + 64]
            xo = observe(X[br])
            b = Batch.from_data_list(
                [Data(x=xo[j], edge_index=ei, edge_attr=ew) for j in range(len(br))]).to(dev)
            out.append(model.features(b).cpu().numpy())
        return np.concatenate(out, 0)

    fit_i = np.where(seed < N_FIT)[0]
    hold_i = np.where((seed >= N_FIT) & (seed < 300))[0]
    Ff, Fh = feats(fit_i), feats(hold_i)
    mu_f, sd_f = Ff.mean(0), Ff.std(0) + 1e-8
    std = lambda F: np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])
    m, Ai, beta = evidence_blr(std(Ff), ylog[fit_i])

    def predict(Phi):
        mean = Phi @ m; epi = np.einsum("ij,jk,ik->i", Phi, Ai, Phi); return mean, 1.0/beta + epi

    yh = ylog[hold_i]; muh, vh = predict(std(Fh))
    T_raw = np.quantile(np.abs(yh - muh) / np.sqrt(vh), 0.95) / Z
    rmse = float(np.sqrt(np.mean((muh - yh)**2)))
    r2 = float(1 - np.sum((muh - yh)**2) / np.sum((yh - yh.mean())**2))
    noise = float(1/np.sqrt(beta))
    print(f"[laplace r={r_obs}] held-out RMSE={rmse:.3f} R2={r2:.3f} noise={noise:.3f} T_raw={T_raw:.2f}", flush=True)


    tpath = os.path.join(TOBE_ROOT, f"branching_r-{r_obs}", f"NewInf_r-{r_obs}_{es}_binom.npy.gz")
    with gzip.open(tpath, "rb") as f:
        O = np.load(f)
    xw = torch.log1p(torch.tensor(O[:, T0:T1] / RESCALE, dtype=torch.float32))
    with torch.no_grad():
        phi_t = model.features(Batch.from_data_list(
            [Data(x=xw, edge_index=ei, edge_attr=ew)]).to(dev)).cpu().numpy()
    mu, var = predict(std(phi_t)); mu, var = mu[0], var[0]
    s = T_raw * np.sqrt(var)
    rhat, lo, hi = np.exp(mu), np.exp(mu - Z*s), np.exp(mu + Z*s)
    tr = float(r_obs)
    covers = lo <= tr <= hi
    print(f"[score r={r_obs} es{es}] true={tr:.3f}  r_hat={rhat:.3f}  CI[{lo:.3f},{hi:.3f}]  "
          f"{'COVERS' if covers else 'MISS'}", flush=True)

    out_csv = os.path.join(OUT_DIR, f"fig5b_r{r_obs}_{es}.csv")
    with open(out_csv, "w") as f:
        f.write("true_r,es,r_hat,lo,hi,noise,T_raw,heldout_rmse,heldout_r2,covers\n")
        f.write(f"{tr},{es},{rhat:.5f},{lo:.5f},{hi:.5f},{noise:.5f},{T_raw:.5f},{rmse:.5f},{r2:.5f},{int(covers)}\n")
    print(f"[laplace r={r_obs}] wrote {out_csv}  in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
