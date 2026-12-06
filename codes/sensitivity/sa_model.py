#!/usr/bin/env python3
"""
sa_model.py — NEW-MODEL inference harness for the Item-1 sensitivity analysis.

This replaces the old GCNBayesian / MC + fixed-floor harness (sa_common.py, archived).
It wraps the FINALISED clean-build Fig-5a model:
    deterministic GNNDet encoder (BatchNorm, log1p features)  +  post-hoc last-layer
    Laplace / evidence-BLR head on the frozen 8-d features, temperature-calibrated.

Exactly reproduces fig5a_clean_build/posthoc_laplace.py, refactored so the (expensive)
per-r head fit is done ONCE and reused across all SA replicates.

Per r:
  fit_head(r)  -> loads det_r-<r>.pt + the per-r grid (dataset_49.pt), fits the evidence-BLR
                  head on seeds [0:N_FIT), calibrates temperature T_raw + affine (a,b) on
                  seeds [240:300), and caches the graph (edge_index/edge_attr) + standardiser.
  head.score(NewInf) -> window[10:59] -> log1p -> encoder features -> BLR predictive
                  (mean mu, var = 1/beta + phi A^-1 phi^T) -> r_hat + 95% CI (temperature-scaled).

The graph fed to the encoder is the ORIGINAL grid graph (unperturbed W_avg). For the
migration mis-specification test the DGP (fast_sim) uses a PERTURBED W, but the encoder
keeps this fixed training-time graph — i.e. "the migration assumption is wrong". No retrain.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


ROOT = str(PACKAGE_ROOT)
CLEAN = str(PACKAGE_ROOT / "codes/fig5a")
sys.path.insert(0, CLEAN)
from gnn_det import GNNDet          # noqa: E402
import dataio                       # noqa: E402  (respects $DATA_ROOT; default = T7 grids)

MODEL_DIR = os.environ.get("MODEL_DIR", str(PACKAGE_ROOT / "data/baseline/checkpoints/fig5a"))
T0     = int(os.environ.get("T_START", "10"))
T_LEN  = int(os.environ.get("T_LEN", "49"))
LOG1P  = os.environ.get("LOG1P", "1") == "1"
N_FIT  = int(os.environ.get("N_FIT", "240"))
DEV    = dataio.get_device(os.environ.get("DEV"))
Z95    = 1.959963984540054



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


def _predict(Phi, m, Ainv, beta):
    mean = Phi @ m
    epi = np.einsum("ij,jk,ik->i", Phi, Ainv, Phi)
    return mean, 1.0 / beta + epi, epi


class Head:
    """A fitted per-r inference head: frozen encoder + evidence-BLR + calibration."""
    def __init__(self, r, model, ei, ew, mu_f, sd_f, m, Ainv, beta,
                 T_raw, T_cal, a, b, rmse, r2, noise):
        self.r = r; self.model = model; self.ei = ei; self.ew = ew
        self.mu_f = mu_f; self.sd_f = sd_f
        self.m = m; self.Ainv = Ainv; self.beta = beta
        self.T_raw = T_raw; self.T_cal = T_cal; self.a = a; self.b = b
        self.rmse = rmse; self.r2 = r2; self.noise = noise

    def _std(self, F):
        return np.hstack([(F - self.mu_f) / self.sd_f, np.ones((len(F), 1))])

    @torch.no_grad()
    def _feats(self, graphs):
        self.model.eval()
        loader = DataLoader(graphs, batch_size=64, shuffle=False)
        return np.concatenate([self.model.features(d.to(DEV)).cpu().numpy() for d in loader], 0)

    def score(self, NewInf, t0=T0, t_len=T_LEN, log1p=LOG1P, recal=False):
        """NewInf: (N, T) integer infections. Returns r_hat + 95% CI (raw temperature-scaled)."""
        win = NewInf[:, t0:t0 + t_len].astype(np.float32)
        if log1p:
            win = np.log1p(win)
        d = Data(x=torch.from_numpy(win), edge_index=self.ei, edge_attr=self.ew)
        phi = self._std(self._feats([d]))
        mu, var, _ = _predict(phi, self.m, self.Ainv, self.beta)
        mu, var = float(mu[0]), float(var[0])
        s = self.T_raw * np.sqrt(var)
        out = dict(r_hat=float(np.exp(mu)), lo=float(np.exp(mu - Z95 * s)),
                   hi=float(np.exp(mu + Z95 * s)), mu=mu, var=var, xsum=float(NewInf.sum()))
        if recal:
            mu_c = self.a + self.b * mu; s_c = self.T_cal * abs(self.b) * np.sqrt(var)
            out.update(r_hat_recal=float(np.exp(mu_c)),
                       lo_recal=float(np.exp(mu_c - Z95 * s_c)),
                       hi_recal=float(np.exp(mu_c + Z95 * s_c)))
        return out


def fit_head(r, subdir=None, n_fit=N_FIT, log1p=LOG1P, verbose=True):
    """Load encoder + grid for dispersion r, fit the evidence-BLR head, calibrate.

    `r` is a string matching the grid dir / checkpoint name (e.g. "1.0", "0.3").
    Returns a Head. Loads the ~3.9 GB grid once (~30 s on CPU).
    """
    graphs, disp, seed = dataio.load_dataset(r, log1p=log1p, subdir=subdir)
    ei, ew = graphs[0].edge_index, graphs[0].edge_attr
    model = GNNDet(49, 128).to(DEV)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"det_r-{r}.pt"), map_location=DEV))
    model.eval()

    h = Head(r, model, ei, ew, None, None, None, None, None, None, None, None, None, None, None, None)
    fit_i  = np.where(seed < n_fit)[0]
    hold_i = np.where((seed >= 240) & (seed < 300))[0]
    Ff = h._feats([graphs[i] for i in fit_i])
    Fh = h._feats([graphs[i] for i in hold_i])
    h.mu_f, h.sd_f = Ff.mean(0), Ff.std(0) + 1e-8
    h.m, h.Ainv, alpha, h.beta = evidence_blr(h._std(Ff), np.log(disp[fit_i]))

    yh = np.log(disp[hold_i]); muh, vh, _ = _predict(h._std(Fh), h.m, h.Ainv, h.beta)
    h.T_raw = np.quantile(np.abs(yh - muh) / np.sqrt(vh), 0.95) / Z95
    h.b, h.a = np.polyfit(muh, yh, 1)
    h.T_cal = np.quantile(np.abs(yh - (h.a + h.b * muh)) / (abs(h.b) * np.sqrt(vh)), 0.95) / Z95
    h.rmse = float(np.sqrt(np.mean((muh - yh) ** 2)))
    h.r2 = float(1 - np.sum((muh - yh) ** 2) / np.sum((yh - yh.mean()) ** 2))
    h.noise = float(1 / np.sqrt(h.beta))
    if verbose:
        print(f"[fit r={r}] dev={DEV} noise={h.noise:.3f} held-out RMSE={h.rmse:.3f} R2={h.r2:.3f} "
              f"T_raw={h.T_raw:.2f} recal(a={h.a:.2f},b={h.b:.2f})", flush=True)
    return h



if __name__ == "__main__":
    import gzip
    r = sys.argv[1] if len(sys.argv) > 1 else "1.0"
    es = sys.argv[2] if len(sys.argv) > 2 else "999"
    h = fit_head(r)
    tobe = (f"{ROOT}/test_nrr_output_pop/tobeinfered/branching_r-{r}/NewInf_r-{r}_{es}.npy.gz")
    with gzip.open(tobe, "rb") as f:
        A = np.load(f)
    o = h.score(A, recal=True)
    print(f"[r={r} es{es}] true={float(r):.3f} r_hat={o['r_hat']:.3f} "
          f"CI[{o['lo']:.3f},{o['hi']:.3f}] xsum={o['xsum']:.3e} "
          f"{'covers' if o['lo'] <= float(r) <= o['hi'] else 'MISS'}")
