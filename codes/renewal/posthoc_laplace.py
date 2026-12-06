#!/usr/bin/env python3
"""
posthoc_laplace.py — STAGE 2: fit a last-layer Laplace / Bayesian-linear-regression head on the
FROZEN deterministic encoder, temperature-calibrate to 95% coverage, and SCORE the held-out
test set (test_B). Mirrors fig5a_clean_build/posthoc_laplace.py (evidence approximation).

Predictive at feature phi:  mean = phi.m ,  var = 1/beta + phi A^-1 phi^T.
Fit the head on FIT_FRAC of train_B; calibrate an interval temperature T on the rest;
apply to every test_B outbreak. Writes results/gnn_test_predictions.csv (idx,true_r,r_hat,lo,hi).
GPU if available. Env: FIT_FRAC(0.8).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, csv, time, numpy as np, torch
from torch_geometric.loader import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnn_det import GNNDet
import graphs_metapop as G

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models"); RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FIT_FRAC = float(os.environ.get("FIT_FRAC", "0.8"))
Z = 1.959963984540054

@torch.no_grad()
def feats(model, graphs):
    model.eval(); loader = DataLoader(graphs, batch_size=64, shuffle=False)
    return np.concatenate([model.features(d.to(DEV)).cpu().numpy() for d in loader], 0)

def evidence_blr(Phi, y, n_iter=200):
    """Bishop 3.5 evidence approximation -> posterior (m, A^-1) + alpha, beta."""
    N, Mdim = Phi.shape
    PtP = Phi.T @ Phi; Pty = Phi.T @ y
    eig = np.linalg.eigvalsh(PtP); alpha, beta = 1e-2, 1.0
    for _ in range(n_iter):
        A = alpha * np.eye(Mdim) + beta * PtP; Ainv = np.linalg.inv(A)
        m = beta * Ainv @ Pty
        gamma = np.sum((beta * eig) / (alpha + beta * eig))
        a_new = gamma / (m @ m + 1e-12); resid = y - Phi @ m
        b_new = (N - gamma) / (resid @ resid + 1e-12)
        if abs(a_new - alpha) < 1e-6 * alpha and abs(b_new - beta) < 1e-6 * beta:
            alpha, beta = a_new, b_new; break
        alpha, beta = a_new, b_new
    A = alpha * np.eye(Mdim) + beta * PtP
    return m, np.linalg.inv(A), alpha, beta

def predict(Phi, m, Ainv, beta):
    mean = Phi @ m
    epi = np.einsum("ij,jk,ik->i", Phi, Ainv, Phi)
    return mean, 1.0 / beta + epi

def read_labels(name):
    d = os.path.join(HERE, "data", name)
    return list(relocated_dict_reader(open(os.path.join(d, "labels.csv"))))   # same order as load_set

def main():
    t0 = time.time(); ei, ew = G.edges()
    model = GNNDet(49, 128, norm=os.environ.get("NORM", "batch")).to(DEV)
    model.load_state_dict(torch.load(os.path.join(MODELS, "model_B_det.pt"), map_location=DEV))
    print(f"[laplace] dev={DEV} loaded model_B_det.pt", flush=True)


    tr_graphs, tr_r, _ = G.load_set("train_B", ei, ew)
    Ftr = feats(model, tr_graphs); ytr = np.log(tr_r)
    rng = np.random.default_rng(0); perm = rng.permutation(len(tr_graphs))
    nfit = int(FIT_FRAC * len(tr_graphs)); fit_i, cal_i = perm[:nfit], perm[nfit:]
    mu_f, sd_f = Ftr[fit_i].mean(0), Ftr[fit_i].std(0) + 1e-8
    std = lambda F: np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])
    m, Ainv, alpha, beta = evidence_blr(std(Ftr[fit_i]), ytr[fit_i])

    muc, vc = predict(std(Ftr[cal_i]), m, Ainv, beta)
    T = np.quantile(np.abs(ytr[cal_i] - muc) / np.sqrt(vc), 0.95) / Z      # interval temperature
    rmse = np.sqrt(np.mean((muc - ytr[cal_i]) ** 2))
    r2 = 1 - np.sum((muc - ytr[cal_i]) ** 2) / np.sum((ytr[cal_i] - ytr[cal_i].mean()) ** 2)
    print(f"[laplace] fit n={len(fit_i)} cal n={len(cal_i)}  noise={1/np.sqrt(beta):.3f} "
          f"cal RMSE(logr)={rmse:.3f} R2={r2:.3f}  T={T:.3f}", flush=True)


    te_graphs, te_r, _ = G.load_set("test_B", ei, ew); te_rows = read_labels("test_B")
    mu, var = predict(std(feats(model, te_graphs)), m, Ainv, beta)
    s = T * np.sqrt(var)
    r_hat, lo, hi = np.exp(mu), np.exp(mu - Z * s), np.exp(mu + Z * s)

    with open(os.path.join(RES, "gnn_test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "true_r", "r_hat", "lo", "hi"])
        for k in range(len(te_graphs)):
            w.writerow([te_rows[k]["idx"], f"{te_r[k]:.6f}", f"{r_hat[k]:.6f}", f"{lo[k]:.6f}", f"{hi[k]:.6f}"])

    for rv in np.unique(te_r):
        msk = te_r == rv
        cov = float(np.mean((lo[msk] <= rv) & (rv <= hi[msk])))
        print(f"  r={rv:6.3f} r_hat_med={np.median(r_hat[msk]):7.3f} cov95={cov:.2f}", flush=True)
    print(f"[laplace] wrote results/gnn_test_predictions.csv  ({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
