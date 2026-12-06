#!/usr/bin/env python3
"""
posthoc_laplace.py <r> <es> — STAGE 2 of the BLL-GNN: post-hoc last-layer Laplace UQ on
the FROZEN deterministic encoder, then score the single held-out (tobeinfered) realisation
for Figure 5a.

Why post-hoc: the encoder is trained deterministically (train_det.py); the Bayesian last
layer is fit AFTERWARDS as a Bayesian linear regression / Laplace on the frozen 8-d features.
Predictive at feature phi:  mean = phi.m ,  var = 1/beta + phi A^-1 phi^T  (input-adaptive
epistemic, no mean-field collapse), temperature-calibrated to 95% coverage on held-out seeds.
A near-identity affine bias-correction (a,b) is also fit on held-out seeds (disjoint from the
scored realisation) and reported.

Split by seed within the per-r grid (RAW features, matched to the manuscript):
  fit   seeds [0:N_FIT)         -> fit the Laplace head (evidence: alpha, beta)
  hold  seeds [240:300)         -> temperature + affine recalibration (independent of `es`)
  score the single realisation  -> Fig-5a point (r_hat + 95% CI)

Cluster env: DATA_ROOT, MODEL_DIR, OUT_DIR, DEV=cuda, SUBDIR (grid dir, e.g. r-<r>_<es>),
NEWINF (full path to the realisation .npy.gz) or TOBE_ROOT (+ NEWINF_FLAT=1 for a flat layout).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, gzip, time, numpy as np, torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnn_det import GNNDet
import dataio

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = dataio.get_device()
N_FIT = int(os.environ.get("N_FIT", "240"))
LOG1P = os.environ.get("LOG1P", "1") == "1"          # must match train_det (log1p: magnitude-robust)
T0    = int(os.environ.get("T_START", "10"))
T1    = T0 + int(os.environ.get("T_LEN", "49"))
MODEL_DIR = os.environ.get("MODEL_DIR", str(PACKAGE_ROOT / "data/baseline/checkpoints/fig5a"))
OUT_DIR   = os.environ.get("OUT_DIR", str(PACKAGE_ROOT / "generated/fig5a")); os.makedirs(OUT_DIR, exist_ok=True)
SUBDIR    = os.environ.get("SUBDIR", "")
Z = 1.959963984540054


@torch.no_grad()
def feats(model, graphs):
    model.eval(); loader = DataLoader(graphs, batch_size=64, shuffle=False)
    return np.concatenate([model.features(d.to(DEV)).cpu().numpy() for d in loader], 0)


def evidence_blr(Phi, y, n_iter=200):
    """Bishop 3.5 evidence approximation -> posterior (m, A^-1) + alpha, beta."""
    N, M = Phi.shape
    PtP = Phi.T @ Phi; Pty = Phi.T @ y
    eig = np.linalg.eigvalsh(PtP)
    alpha, beta = 1e-2, 1.0
    for _ in range(n_iter):
        A = alpha * np.eye(M) + beta * PtP
        Ainv = np.linalg.inv(A)
        m = beta * Ainv @ Pty
        gamma = np.sum((beta * eig) / (alpha + beta * eig))
        alpha_new = gamma / (m @ m + 1e-12)
        resid = y - Phi @ m
        beta_new = (N - gamma) / (resid @ resid + 1e-12)
        if abs(alpha_new - alpha) < 1e-6 * alpha and abs(beta_new - beta) < 1e-6 * beta:
            alpha, beta = alpha_new, beta_new; break
        alpha, beta = alpha_new, beta_new
    A = alpha * np.eye(M) + beta * PtP
    return m, np.linalg.inv(A), alpha, beta


def predict(Phi, m, Ainv, beta):
    mean = Phi @ m
    epi = np.einsum("ij,jk,ik->i", Phi, Ainv, Phi)     # phi A^-1 phi^T (epistemic)
    return mean, 1.0 / beta + epi, epi


def newinf_path(r, es):
    if os.environ.get("NEWINF"):
        return os.environ["NEWINF"]
    root = os.environ.get("TOBE_ROOT", str(PACKAGE_ROOT / "data/inputs/original/test_nrr_output_pop/tobeinfered"))
    if not root:
        raise RuntimeError("Set TOBE_ROOT to the directory containing held-out trajectories")
    fn = f"NewInf_r-{r}_{es}.npy.gz"
    return f"{root}/{fn}" if os.environ.get("NEWINF_FLAT") == "1" else f"{root}/branching_r-{r}/{fn}"


def main():
    r, es = sys.argv[1], sys.argv[2]; t0 = time.time()
    graphs, disp, seed = dataio.load_dataset(r, log1p=LOG1P, subdir=SUBDIR or None)
    ei, ew = graphs[0].edge_index, graphs[0].edge_attr
    model = GNNDet(49, 128).to(DEV)
    ckpt = os.path.join(MODEL_DIR, f"det_r-{r}.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEV))
    print(f"[r-{r}] dev={DEV} ckpt={ckpt} log1p={LOG1P} window[{T0}:{T1}]", flush=True)

    fit_i  = np.where(seed < N_FIT)[0]
    hold_i = np.where((seed >= 240) & (seed < 300))[0]      # temperature + recal + diagnostics
    Ff = feats(model, [graphs[i] for i in fit_i]); Fh = feats(model, [graphs[i] for i in hold_i])
    mu_f, sd_f = Ff.mean(0), Ff.std(0) + 1e-8
    std = lambda F: np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])
    m, Ainv, alpha, beta = evidence_blr(std(Ff), np.log(disp[fit_i]))

    yh = np.log(disp[hold_i]); muh, vh, epi_h = predict(std(Fh), m, Ainv, beta)
    T_raw = np.quantile(np.abs(yh - muh) / np.sqrt(vh), 0.95) / Z            # interval temperature
    b, a = np.polyfit(muh, yh, 1)                                            # affine bias-correction
    T_cal = np.quantile(np.abs(yh - (a + b * muh)) / (abs(b) * np.sqrt(vh)), 0.95) / Z
    # held-out recovery diagnostics
    rmse = np.sqrt(np.mean((muh - yh) ** 2)); r2 = 1 - np.sum((muh - yh)**2)/np.sum((yh-yh.mean())**2)
    epi_std = np.sqrt(epi_h); noise = 1/np.sqrt(beta)
    print(f"[r-{r}] evidence noise={noise:.3f}  held-out RMSE(logr)={rmse:.3f} R2={r2:.3f}  "
          f"epi_std med={np.median(epi_std):.3f} (CV {epi_std.std()/epi_std.mean():.2f})  "
          f"T_raw={T_raw:.2f} recal(a={a:.2f},b={b:.2f})", flush=True)


    with gzip.open(newinf_path(r, es), "rb") as f:
        A = np.load(f)
    win = A[:, T0:T1].astype(np.float32); win = np.log1p(win) if LOG1P else win
    phi = std(feats(model, [Data(x=torch.from_numpy(win), edge_index=ei, edge_attr=ew)]))
    mu, var, _ = predict(phi, m, Ainv, beta); mu, var = mu[0], var[0]

    s_raw = T_raw * np.sqrt(var)
    r_raw, lo_raw, hi_raw = np.exp(mu), np.exp(mu - Z*s_raw), np.exp(mu + Z*s_raw)
    mu_c = a + b * mu; s_cal = T_cal * abs(b) * np.sqrt(var)
    r_cal, lo_cal, hi_cal = np.exp(mu_c), np.exp(mu_c - Z*s_cal), np.exp(mu_c + Z*s_cal)
    tr = float(r)
    print(f"[r-{r} es{es}] true={tr:.3f} | RAW r_hat={r_raw:.3f} CI[{lo_raw:.3f},{hi_raw:.3f}] "
          f"| RECAL r_hat={r_cal:.3f} CI[{lo_cal:.3f},{hi_cal:.3f}]  "
          f"{'covers' if lo_raw<=tr<=hi_raw else 'MISS'}", flush=True)

    out_csv = os.path.join(OUT_DIR, f"fig5a_r{r}_{es}.csv")
    with open(out_csv, "w") as f:
        f.write("true_r,es,r_hat,lo,hi,r_hat_recal,lo_recal,hi_recal,noise,T_raw,a,b,heldout_rmse,heldout_r2\n")
        f.write(f"{tr},{es},{r_raw:.5f},{lo_raw:.5f},{hi_raw:.5f},{r_cal:.5f},{lo_cal:.5f},{hi_cal:.5f},"
                f"{noise:.5f},{T_raw:.5f},{a:.5f},{b:.5f},{rmse:.5f},{r2:.5f}\n")
    np.savez(os.path.join(OUT_DIR, f"tobe_r-{r}.npz"),
             true_r=tr, es=int(es), r_hat=float(r_raw), lo=float(lo_raw), hi=float(hi_raw),
             r_hat_recal=float(r_cal), lo_recal=float(lo_cal), hi_recal=float(hi_cal),
             a=float(a), b=float(b), noise=float(noise), T_raw=float(T_raw))
    print(f"[r-{r}] wrote {out_csv}  in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
