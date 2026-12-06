"""Input-dependent uncertainty fitted with WIS on frozen log-r predictions.

The predictive median is never trained here. The new standard deviation is
sqrt(residual_sd(features)**2 + frozen_epistemic_variance). Training and
validation samples must be disjoint from encoder fitting/model selection.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import copy
from statistics import NormalDist
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LEVELS = np.array([.25, .5, .75, .9, .95], dtype=np.float64)
Z = np.array([NormalDist().inv_cdf((1 + q) / 2) for q in LEVELS])


def wis_numpy(y, mu, sd):
    """Standard WIS on log-r, with alpha/2 interval weights and median weight 1/2."""
    y, mu, sd = [np.asarray(x, dtype=float) for x in (y, mu, sd)]
    half = sd[:, None] * Z
    lo, hi = mu[:, None] - half, mu[:, None] + half
    alpha = 1 - LEVELS
    score = hi - lo + 2 / alpha * (np.maximum(lo - y[:, None], 0)
                                  + np.maximum(y[:, None] - hi, 0))
    return (.5 * np.abs(y - mu) + (alpha / 2 * score).sum(1)) / (len(Z) + .5)


def wis_torch(y, mu, sd):
    z = torch.as_tensor(Z, dtype=sd.dtype, device=sd.device)
    alpha = torch.as_tensor(1 - LEVELS, dtype=sd.dtype, device=sd.device)
    half = sd[:, None] * z
    lo, hi = mu[:, None] - half, mu[:, None] + half
    score = hi - lo + 2 / alpha * (F.relu(lo - y[:, None]) + F.relu(y[:, None] - hi))
    return (.5 * (y - mu).abs() + (alpha / 2 * score).sum(1)) / (len(Z) + .5)


def predictors(features, mu):
    """Only quantities observable at prediction time; true r is not a predictor."""
    mu = np.asarray(mu).reshape(-1, 1)
    return np.hstack([features, mu, mu ** 2])


class ScaleNet(nn.Module):
    def __init__(self, n_inputs, initial_sd, adaptive=True):
        super().__init__()
        self.adaptive = adaptive
        if adaptive:
            self.net = nn.Sequential(nn.Linear(n_inputs, 8), nn.Tanh(), nn.Linear(8, 1))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, float(np.log(np.expm1(initial_sd))))
        else:
            self.raw = nn.Parameter(torch.tensor(float(np.log(np.expm1(initial_sd)))))

    def forward(self, x, epistemic):
        raw = self.net(x).squeeze(-1) if self.adaptive else self.raw.expand(len(x))
        residual_sd = F.softplus(raw) + 1e-5
        return torch.sqrt(residual_sd.square() + epistemic.clamp_min(0))


def fit_scale(features, mu, epistemic, y, fit_mask, val_mask, initial_sd,
              adaptive=True, max_epochs=1500, patience=150):
    """Fit WIS alone; validation WIS selects the epoch. No coverage penalty."""
    assert not np.any(fit_mask & val_mask)
    assert fit_mask.sum() and val_mask.sum()
    torch.manual_seed(20261029)
    x = predictors(features, mu)
    center, scale = x[fit_mask].mean(0), x[fit_mask].std(0) + 1e-8
    xt = torch.as_tensor((x - center) / scale, dtype=torch.float64)
    mt, et, yt = [torch.as_tensor(a, dtype=torch.float64) for a in (mu, epistemic, y)]
    ft, vt = torch.as_tensor(fit_mask), torch.as_tensor(val_mask)
    model = ScaleNet(x.shape[1], initial_sd, adaptive).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-3 if adaptive else 0)
    best, best_epoch, state = float("inf"), 0, None
    trace = []
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = wis_torch(yt[ft], mt[ft], model(xt[ft], et[ft])).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        with torch.no_grad():
            value = float(wis_torch(yt[vt], mt[vt], model(xt[vt], et[vt])).mean())
        if epoch % 25 == 0:
            trace.append(dict(epoch=epoch, fit_wis=float(loss.detach()), val_wis=value))
        if value < best - 1e-8:
            best, best_epoch = value, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    metadata = dict(adaptive=adaptive, n_inputs=x.shape[1], initial_sd=float(initial_sd),
                    center=center.tolist(), scale=scale.tolist(),
                    best_epoch=best_epoch, best_val_wis=best, final_epoch=epoch,
                    n_fit=int(fit_mask.sum()), n_val=int(val_mask.sum()), trace=trace,
                    levels=LEVELS.tolist(), weight_decay=1e-3 if adaptive else 0.,
                    objective="WIS on log-r with weight decay; no calibration penalty")
    return model, metadata


@torch.no_grad()
def predict_scale(model, metadata, features, mu, epistemic):
    x = predictors(features, mu)
    x = (x - np.array(metadata["center"])) / np.array(metadata["scale"])
    return model(torch.as_tensor(x, dtype=torch.float64),
                 torch.as_tensor(epistemic, dtype=torch.float64)).numpy()
