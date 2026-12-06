"""Fit temperature and WIS using only the existing indices 180--299.

Encoder/head predictions are fixed. Five folds group realization rank across
all r values. CV chooses constant versus small adaptive residual uncertainty,
then the chosen model is refitted on all 120 outbreaks per r. The previous
encoder-selection overlap with indices 180--239 is documented, not erased.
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

OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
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


def main():
    torch.set_num_threads(1)
    freeze_path = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_freeze.json')
    if freeze_path.exists():
        freeze = relocated_json_loads(freeze_path.read_text())
        assert all(hashlib.sha256(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / name).read_bytes()).hexdigest() == digest
                   for name, digest in freeze['files'].items())
        print('Verified existing calibration freeze; no refitting.', flush=True)
        return
    summary = dict(method="WIS on log-r; fixed medians; residual scale plus frozen epistemic variance",
                   nominal_levels=LEVELS.tolist(), calibration_indices=[180, 299],
                   validation_design="5-fold grouped by realization rank modulo 5 across all r; no new test data used",
                   historical_caveat="Indices 180--239 previously selected the encoder checkpoint; 240--299 were previously inspected test data",
                   candidates=["constant", "adaptive_8_tanh"], results={})
    for r0 in ('1.5', '2.5', '5.5'):
        start = time.time()
        data = np.load((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / f'data/frozen_R0-{r0}.npz')
        mask = data['realization'] >= 180
        features, mu, epi, y, realization = [data[k][mask] for k in ('features', 'mu', 'epistemic', 'y', 'realization')]
        assert len(y) == 2520
        temperature = float(np.quantile(abs(y - mu) / np.sqrt(data['variance'][mask]), .95) / NormalDist().inv_cdf(.975))
        progress = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / f'results/cv_progress_R0-{r0}.json'
        cv = relocated_json_loads(progress.read_text()) if progress.exists() else {}
        models_dir = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibrators')
        models_dir.mkdir(exist_ok=True)
        for adaptive in (False, True):
            name = 'adaptive_8_tanh' if adaptive else 'constant'
            folds = cv.get(name, {}).get('folds', [])
            for fold in range(5):
                if len(folds) > fold:
                    continue
                val = (realization - 180) % 5 == fold
                model, metadata = fit(features, mu, epi, y, ~val,
                                      1 / np.sqrt(float(data['beta'])), adaptive, val_mask=val,
                                      seed=20261112 + fold)
                sd = predict_scale(model, metadata, features[val], mu[val], epi[val])
                score = float(wis_numpy(y[val], mu[val], sd).mean())
                folds.append(dict(fold=fold, n_fit=int((~val).sum()), n_validation=int(val.sum()),
                                  validation_wis=score, metadata=metadata))
                cv[name] = dict(mean_validation_wis=float(np.mean([f['validation_wis'] for f in folds])), folds=folds)
                write_json(progress, cv)
                print(f'R0={r0} {name} fold={fold} WIS={score:.6f} epoch={metadata["best_epoch"]}', flush=True)
            cv[name] = dict(mean_validation_wis=float(np.mean([f['validation_wis'] for f in folds])), folds=folds)
        chosen = min(cv, key=lambda key: cv[key]['mean_validation_wis'])
        epochs = int(np.median([f['metadata']['best_epoch'] for f in cv[chosen]['folds']]))
        model, metadata = fit(features, mu, epi, y, np.ones(len(y), dtype=bool),
                              1 / np.sqrt(float(data['beta'])), chosen != 'constant', epochs=epochs)
        state = models_dir / f'wis_R0-{r0}.pt'
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        write_bytes(state, buffer.getvalue())
        record = dict(R0=r0, n_calibration=2520, outbreaks_per_r=120,
                      temperature120=temperature, reconstructed_temperature60=float(data['original_temperature']),
                      chosen=chosen, cross_validation=cv, final_fit=metadata,
                      state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                      fitting_seconds=time.time()-start)
        write_json(models_dir / f'wis_R0-{r0}.json', record)
        summary['results'][r0] = record
        write_json((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_development.json'), summary)
        print(f'R0={r0} chosen={chosen}; T120={temperature:.6f}; {time.time()-start:.1f}s', flush=True)
    # Scoring refuses to run without this completed freeze manifest.
    freeze = dict(calibrators_frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  new_test_predictions_used_for_selection=False,
                  files={str(p.relative_to((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200'))): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibrators')).iterdir())},
                  development_summary_sha256=hashlib.sha256(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/calibration_development.json')).read_bytes()).hexdigest())
    write_json(freeze_path, freeze)


if __name__ == '__main__':
    main()
