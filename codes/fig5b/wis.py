"""WIS scale kernel with fixed encoder/BLR means and epistemic variance.

Current Fig.5a uses adaptive scales, five-fold rank-grouped epoch selection,
and a final fit on120 fresh outbreaks per training-grid r. No model is fitted
by importing this module. Architecture and inference predictors are explicit
in the calling run, and true r is used only as the loss target.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import copy
import hashlib
import io
import json
from statistics import NormalDist
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from io_utils import write_bytes, write_json

OUT = (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')
LEVELS = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99])
Z = np.array([NormalDist().inv_cdf((1 + q) / 2) for q in LEVELS])


def wis_numpy(y, mu, sd):
    y, mu, sd = [np.asarray(x, dtype=float) for x in (y, mu, sd)]
    alpha = 1 - LEVELS
    half = sd[:, None] * Z
    lower, upper = mu[:, None] - half, mu[:, None] + half
    score = upper - lower + 2 / alpha * (np.maximum(lower - y[:, None], 0) + np.maximum(y[:, None] - upper, 0))
    return (.5 * abs(y - mu) + (alpha / 2 * score).sum(1)) / (len(Z) + .5)


def wis_torch(y, mu, sd):
    z = torch.as_tensor(Z, dtype=sd.dtype)
    alpha = torch.as_tensor(1 - LEVELS, dtype=sd.dtype)
    half = sd[:, None] * z
    lower, upper = mu[:, None] - half, mu[:, None] + half
    score = upper - lower + 2 / alpha * (F.relu(lower - y[:, None]) + F.relu(y[:, None] - upper))
    return (.5 * abs(y - mu) + (alpha / 2 * score).sum(1)) / (len(Z) + .5)


def predictors(features, mu):
    return np.column_stack([features, mu, mu ** 2])


class ScaleNet(nn.Module):
    def __init__(self, n_inputs, initial_sd, adaptive):
        super().__init__()
        self.adaptive = adaptive
        initial = float(np.log(np.expm1(initial_sd)))
        if adaptive:
            self.net = nn.Sequential(nn.Linear(n_inputs, 8), nn.Tanh(), nn.Linear(8, 1))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, initial)
        else:
            self.raw = nn.Parameter(torch.tensor(initial))

    def forward(self, x, epistemic):
        raw = self.net(x).squeeze(-1) if self.adaptive else self.raw.expand(len(x))
        residual = F.softplus(raw) + 1e-5
        return torch.sqrt(residual ** 2 + epistemic.clamp_min(0))


def fit(features, mu, epi, y, fit_mask, initial_sd, adaptive, val_mask=None, epochs=1200, seed=20261112):
    torch.manual_seed(seed)
    x = predictors(features, mu)
    center, scale = x[fit_mask].mean(0), x[fit_mask].std(0) + 1e-8
    xt = torch.as_tensor((x - center) / scale, dtype=torch.float64)
    mt, et, yt = [torch.as_tensor(a, dtype=torch.float64) for a in (mu, epi, y)]
    fm = torch.as_tensor(fit_mask)
    vm = torch.as_tensor(val_mask) if val_mask is not None else None
    model = ScaleNet(x.shape[1], initial_sd, adaptive).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.001 if adaptive else 0)
    best, best_epoch, state = float('inf'), 0, None
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = wis_torch(yt[fm], mt[fm], model(xt[fm], et[fm])).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if vm is not None:
            with torch.no_grad():
                value = float(wis_torch(yt[vm], mt[vm], model(xt[vm], et[vm])).mean())
            if value < best - 1e-8:
                best, best_epoch, state = value, epoch, copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= 120:
                break
    if vm is not None:
        model.load_state_dict(state)
    model.eval()
    metadata = dict(center=center.tolist(), scale=scale.tolist(), adaptive=adaptive,
                    n_inputs=x.shape[1], initial_sd=float(initial_sd),
                    epochs=epochs if vm is None else epoch + 1,
                    best_epoch=best_epoch + 1 if vm is not None else epochs,
                    best_validation_wis=best if vm is not None else None,
                    seed=seed, weight_decay=.001 if adaptive else 0., learning_rate=.01)
    return model, metadata


@torch.no_grad()
def predict_scale(model, metadata, features, mu, epi):
    x = (predictors(features, mu) - np.array(metadata['center'])) / np.array(metadata['scale'])
    return model(torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(epi, dtype=torch.float64)).numpy()

