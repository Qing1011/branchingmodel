"""Recover frozen features and the training-only BLR; verify raw-data provenance."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

HERE = (PACKAGE_ROOT / 'codes/fig4')
OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
PROJECT = PACKAGE_ROOT
BASELINE = (PACKAGE_ROOT / 'data/baseline')
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/fig4')))
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/fig5a')))
import fig4_data
from gnn_det import GNNDet
import posthoc_laplace as pl
from simulator import R_VALUES


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def features(model, graphs, device, batch_size=64):
    model.eval()
    values = []
    for data in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        values.append(model.features(data.to(device)).cpu().numpy())
    return np.concatenate(values)


def main():
    torch.set_num_threads(4)
    device = fig4_data.get_device()
    report = dict(device=device, encoder_retrained=False, blr_fit_indices=[0, 179],
                  calibration_indices=[180, 299], selection_caveat="Encoder checkpoint previously selected using indices 180--239")
    for r0 in ("1.5", "2.5", "5.5"):
        start = time.time()
        destination = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / f"data/frozen_R0-{r0}.npz"
        if destination.exists():
            print(f"Existing {destination.name}; skip", flush=True)
            continue
        graphs = torch.load(fig4_data.grid_path(r0), weights_only=False)
        y = np.array([float(g.y.reshape(-1)[0]) for g in graphs])
        r_indices = np.array([np.abs(np.log(R_VALUES) - value).argmin() for value in y])
        realization = np.zeros(len(graphs), dtype=int)
        raw_checks = []
        for ri, r in enumerate(R_VALUES):
            indices = np.flatnonzero(r_indices == ri)
            assert len(indices) == 300
            realization[indices] = np.arange(300)
            for ordinal in (0, 179, 180, 239, 240, 299):
                raw = external_path('/Volumes/T7/Branching_data/branching_R0/R0_seed-100') / f"branching_R0-{r0}_r-{r}"
                raw = raw / f"NewInf_R0-{r0}_r-{r}_{ordinal + 1}.npy.gz"
                with gzip.open(raw, "rb") as handle:
                    counts = np.load(handle)
                assert counts[:, 0].sum() == 100 and counts[1858, 0] == 100
                assert np.array_equal(graphs[indices[ordinal]].x.numpy(), counts[:, 10:60].astype(np.float32)), str(raw)
                raw_checks.append(dict(r=r, ordinal=ordinal, raw_file=str(raw), sha256=digest(raw)))
        graph_template = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/data/graph_template.pt')
        if not graph_template.exists():
            torch.save(dict(edge_index=graphs[0].edge_index, edge_attr=graphs[0].edge_attr), graph_template)
        for g in graphs:
            g.x = torch.log1p(g.x[:, :49].float())
        ckpt = (PACKAGE_ROOT / 'data/baseline') / f"checkpoints/fig4/det_R0-{r0}.pt"
        model = GNNDet(49, 128).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        f = features(model, graphs, device)
        fit = realization < 180
        center, scale = f[fit].mean(0), f[fit].std(0) + 1e-8
        phi = np.hstack([(f - center) / scale, np.ones((len(f), 1))])
        m, ainv, alpha, beta = pl.evidence_blr(phi[fit], y[fit])
        mu, variance, epistemic = pl.predict(phi, m, ainv, beta)
        cal60 = (realization >= 180) & (realization < 240)
        temperature60 = float(np.quantile(np.abs(y[cal60] - mu[cal60]) / np.sqrt(variance[cal60]), .95) / pl.Z)
        archived = list(relocated_dict_reader(((PACKAGE_ROOT / 'data/baseline') / f"results/fig4/fig4_R0-{r0}.csv").open()))
        errors = []
        for row in archived:
            ri = int(np.argmin(np.abs(np.array(R_VALUES) - float(row['true_r']))))
            idx = np.flatnonzero((r_indices == ri) & (realization == int(row['seed'])))[0]
            errors.append([abs(mu[idx] - float(row['mu'])),
                           abs(temperature60 * np.sqrt(variance[idx]) - float(row['sd']))])
        errors = np.max(errors, axis=0)
        # Archived outputs round to 5 decimals; device-level differences recorded.
        assert errors.max() < .002, f"Unexpected reconstruction mismatch {errors}"
        np.savez(destination, features=f, y=y, true_r=np.array(R_VALUES)[r_indices],
                 realization=realization, mu=mu, variance=variance, epistemic=epistemic,
                 center=center, scale=scale, m=m, ainv=ainv, alpha=alpha, beta=beta,
                 original_temperature=temperature60)
        report[r0] = dict(checkpoint_sha256=digest(ckpt), raw_grid_exact_matches=len(raw_checks),
                          raw_checks=raw_checks, reconstructed_original_temperature=temperature60,
                          max_archived_mu_difference=float(errors[0]), max_archived_sd_difference=float(errors[1]),
                          alpha=float(alpha), beta=float(beta), elapsed_seconds=time.time() - start)
        ((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/frozen_model_reconstruction.json')).write_text(json.dumps(report, indent=2) + "\n")
        print(f"R0={r0}: {len(raw_checks)} raw/grid exact matches; {device}; differences={errors}; {time.time()-start:.1f}s", flush=True)
        del graphs, model
        if device == 'mps':
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
