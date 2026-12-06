"""WIS residual calibration for a frozen bivariate Gaussian on log dispersion.

Only residual scales are learned. Full Bayesian parameter covariance is added
unchanged. The loss averages WIS for pre, post and post-minus-pre. Artifacts are
plain JSON; prediction bundles are NPZ with no pickled objects.
"""
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LEVELS = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99])
Z = np.array([NormalDist().inv_cdf((1 + q) / 2) for q in LEVELS])
DIRECTIONS = np.array([[1., 0.], [0., 1.], [-1., 1.]])
NAMES = ("log_r_pre", "log_r_post", "log_ratio")
SCHEMA = "joint-wis-v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_new(path, data):
    """Publish a complete artifact atomically, refusing to replace an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wis-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def write_json(path, value):
    write_new(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def outbreak_ids(X):
    """Content IDs of latent epidemics, independent of labels, paths or observation redraws."""
    ids = []
    for x in X:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        a = np.ascontiguousarray(x, dtype="<f4")
        h = hashlib.sha256(str(a.shape).encode() + a.tobytes())
        ids.append(h.hexdigest())
    return np.array(ids)


def require_disjoint(a, b, message="latent outbreaks overlap"):
    overlap = set(np.asarray(a).astype(str)) & set(np.asarray(b).astype(str))
    if overlap:
        raise ValueError(f"{message}: {len(overlap)} shared outbreak(s)")


def validate_covariance(cov, name="covariance"):
    cov = np.asarray(cov, dtype=float)
    if cov.shape[-2:] != (2, 2) or not np.isfinite(cov).all():
        raise ValueError(f"{name} must be finite with trailing shape (2,2)")
    if not np.allclose(cov, cov.swapaxes(-1, -2), atol=1e-10, rtol=1e-10):
        raise ValueError(f"{name} must be symmetric")
    if np.min(np.linalg.eigvalsh(cov)) < -1e-10:
        raise ValueError(f"{name} must be positive semidefinite")
    return cov


def wis_numpy(y, mu, sd):
    """Elementwise WIS; any broadcast-compatible observation dimensions are supported."""
    y, mu, sd = np.broadcast_arrays(*[np.asarray(x, float) for x in (y, mu, sd)])
    if not all(np.isfinite(x).all() for x in (y, mu, sd)) or np.any(sd < 0):
        raise ValueError("WIS inputs must be finite and sd nonnegative")
    alpha = 1 - LEVELS
    lo, hi = mu[..., None] - sd[..., None] * Z, mu[..., None] + sd[..., None] * Z
    score = hi - lo + 2 / alpha * (np.maximum(lo - y[..., None], 0)
                                   + np.maximum(y[..., None] - hi, 0))
    return (.5 * abs(y - mu) + (alpha / 2 * score).sum(-1)) / (len(Z) + .5)


def wis_torch(y, mu, sd):
    z = torch.as_tensor(Z, dtype=sd.dtype, device=sd.device)
    alpha = torch.as_tensor(1 - LEVELS, dtype=sd.dtype, device=sd.device)
    lo, hi = mu[..., None] - sd[..., None] * z, mu[..., None] + sd[..., None] * z
    score = hi - lo + 2 / alpha * (F.relu(lo - y[..., None]) + F.relu(y[..., None] - hi))
    return (.5 * abs(y - mu) + (alpha / 2 * score).sum(-1)) / (len(Z) + .5)


def project(mu, covariance):
    mu = np.asarray(mu, float)
    covariance = validate_covariance(covariance)
    variance = np.einsum("ki,nij,kj->nk", DIRECTIONS, covariance, DIRECTIONS)
    return mu @ DIRECTIONS.T, np.sqrt(np.maximum(variance, 0))


def scale_inputs(features, mu):
    return np.column_stack([features, mu, mu ** 2])


def residual_parameters(cov):
    cov = validate_covariance(cov, "residual covariance")
    if cov.shape != (2, 2) or np.any(np.diag(cov) <= 0):
        raise ValueError("residual covariance must have two positive marginal variances")
    sd = np.sqrt(np.diag(cov))
    return sd, cov / np.outer(sd, sd)


class ScaleModel(nn.Module):
    def __init__(self, n_inputs, initial_sd, adaptive):
        super().__init__()
        self.adaptive = adaptive
        raw = torch.as_tensor(initial_sd, dtype=torch.float64)
        raw = raw + torch.log(-torch.expm1(-raw))  # stable inverse softplus
        if adaptive:
            self.net = nn.Sequential(nn.Linear(n_inputs, 8), nn.Tanh(), nn.Linear(8, 2)).double()
            nn.init.zeros_(self.net[-1].weight)
            with torch.no_grad():
                self.net[-1].bias.copy_(raw)
        else:
            self.raw = nn.Parameter(raw.clone())

    def forward(self, x):
        raw = self.net(x) if self.adaptive else self.raw.expand(len(x), 2)
        return F.softplus(raw) + 1e-8


@contextmanager
def reproducible_cpu(seed):
    """Do not alter the caller's torch RNG or thread settings."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            yield
    finally:
        torch.set_num_threads(threads)


def grouped_folds(y, groups, n_folds=5, seed=20261201):
    """Balance joint-label strata; keep every redraw of a latent epidemic in one fold."""
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    if n_folds < 2 or len(unique) < n_folds:
        raise ValueError("need at least n_folds distinct latent outbreaks")
    for g in range(len(unique)):
        if not np.allclose(y[inverse == g], y[first[g]], atol=1e-8, rtol=0):
            raise ValueError("one latent outbreak has conflicting labels")
    _, strata = np.unique(np.round(y[first], 7), axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    assignments = np.empty(len(unique), dtype=int)
    totals = np.zeros(n_folds, dtype=int)
    for s in rng.permutation(np.unique(strata)):
        local = np.zeros(n_folds, dtype=int)
        for g in rng.permutation(np.flatnonzero(strata == s)):
            eligible = np.flatnonzero(local == local.min())
            eligible = eligible[totals[eligible] == totals[eligible].min()]
            f = int(rng.choice(eligible))
            assignments[g] = f
            local[f] += 1
            totals[f] += 1
    return assignments[inverse]


def _fit(features, mu, epi, y, residual_cov, fit, val=None, *, adaptive=False,
         epochs=1200, patience=120, seed=20261201):
    initial_sd, corr = residual_parameters(residual_cov)
    x = scale_inputs(features, mu)
    center, scale = x[fit].mean(0), x[fit].std(0) + 1e-8
    xt, mt, et, yt, rt = [torch.as_tensor(a, dtype=torch.float64) for a in
                         ((x - center) / scale, mu, epi, y, corr)]
    directions = torch.as_tensor(DIRECTIONS, dtype=torch.float64)
    target, means = yt @ directions.T, mt @ directions.T

    def loss(model, mask):
        scales = model(xt[mask])
        cov = et[mask] + scales[:, :, None] * rt * scales[:, None, :]
        var = torch.einsum("ki,nij,kj->nk", directions, cov, directions)
        return wis_torch(target[mask], means[mask], var.clamp_min(1e-20).sqrt()).mean()

    with reproducible_cpu(seed):
        model = ScaleModel(x.shape[1], initial_sd, adaptive)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01,
                                     weight_decay=.001 if adaptive else 0.)
        best, best_epoch, best_state = float("inf"), 0, None
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            value = loss(model, fit)
            if not torch.isfinite(value):
                raise ValueError("non-finite calibration loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            if val is not None:
                with torch.no_grad():
                    score = float(loss(model, val))
                if score < best - 1e-8:
                    best, best_epoch = score, epoch
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if epoch - best_epoch >= patience:
                    break
        if val is not None:
            model.load_state_dict(best_state)
        artifact = dict(adaptive=adaptive, n_inputs=x.shape[1], initial_sd=initial_sd.tolist(),
                        correlation=corr.tolist(), center=center.tolist(), scale=scale.tolist(),
                        state={k: v.detach().tolist() for k, v in model.state_dict().items()},
                        epochs=epochs if val is None else best_epoch,
                        learning_rate=.01, weight_decay=.001 if adaptive else 0., seed=seed)
    return artifact, (None if val is None else best)


def predict(calibrator, features, mu, epistemic_cov):
    """Return fixed means and a full covariance. True labels are never inputs."""
    spec = calibrator.get("scale_model", calibrator)
    x = scale_inputs(np.asarray(features, float), np.asarray(mu, float))
    epi = validate_covariance(epistemic_cov, "epistemic covariance")
    center, scale = np.asarray(spec["center"]), np.asarray(spec["scale"])
    if (x.shape[1] != spec["n_inputs"] or epi.shape != (len(x), 2, 2)
            or not np.isfinite(x).all() or np.any(scale <= 0)):
        raise ValueError("prediction features/epistemic covariance do not match calibrator")
    # NumPy inference avoids reinitializing a torch network or changing any RNG state.
    state = {k: np.asarray(v, float) for k, v in spec["state"].items()}
    if spec["adaptive"]:
        h = np.tanh(((x - center) / scale) @ state["net.0.weight"].T + state["net.0.bias"])
        raw = h @ state["net.2.weight"].T + state["net.2.bias"]
    else:
        raw = np.broadcast_to(state["raw"], (len(x), 2))
    sd = np.logaddexp(0, raw) + 1e-8
    cov = epi + sd[:, :, None] * np.asarray(spec["correlation"]) * sd[:, None, :]
    validate_covariance(cov)
    return np.asarray(mu, float).copy(), cov


def validate_bundle(bundle, labeled=True):
    n = len(bundle["mu"])
    for key, shape in (("mu", (n, 2)), ("epistemic_cov", (n, 2, 2)),
                       ("temperature_cov", (n, 2, 2))):
        a = np.asarray(bundle[key])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"invalid bundle array {key}")
    features = np.asarray(bundle["features"])
    if n == 0 or features.ndim != 2 or len(features) != n or not np.isfinite(features).all():
        raise ValueError("bundle needs nonempty finite features")
    for key in ("epistemic_cov", "temperature_cov"):
        validate_covariance(bundle[key], key)
    residual_parameters(bundle["residual_cov"])
    if labeled:
        if bundle["y"].shape != (n, 2) or not np.isfinite(bundle["y"]).all():
            raise ValueError("bundle needs two finite log-parameter labels")
    if np.asarray(bundle["groups"]).shape != (n,):
        raise ValueError("bundle needs one latent-outbreak ID per observation")
    provenance = bundle["provenance"]
    if not provenance.get("predictor_id") or not provenance.get("role"):
        raise ValueError("bundle provenance needs predictor_id and role")


def save_bundle(path, bundle):
    validate_bundle(bundle, labeled="y" in bundle)
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: v for k, v in bundle.items() if k != "provenance"},
                        provenance_json=np.array(json.dumps(bundle["provenance"], allow_nan=False)))
    write_new(path, buf.getvalue())


def load_bundle(path):
    with np.load(path, allow_pickle=False) as data:
        bundle = {k: data[k] for k in data.files if k != "provenance_json"}
        bundle["provenance"] = json.loads(str(data["provenance_json"]))
    validate_bundle(bundle, labeled="y" in bundle)
    return bundle


def fit_calibrator(bundle, *, epochs=1200, patience=120, n_folds=5, seed=20261201):
    validate_bundle(bundle)
    if bundle["provenance"]["role"] != "calibration":
        raise ValueError("fit requires a calibration-role bundle")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    groups = np.asarray(bundle["groups"]).astype(str)
    excluded = bundle["provenance"].get("excluded_outbreak_ids")
    if excluded is None:
        raise ValueError("missing predictor-fitting outbreak exclusion record")
    require_disjoint(groups, excluded, "calibration overlaps predictor fitting")
    features, mu, epi, y, residual = [bundle[k] for k in
                                     ("features", "mu", "epistemic_cov", "y", "residual_cov")]
    folds = grouped_folds(y, groups, n_folds, seed)
    cv = {}
    for adaptive in (False, True):
        name = "adaptive_8_tanh" if adaptive else "constant"
        rows = []
        for fold in range(n_folds):
            mask = folds != fold
            model, score = _fit(features, mu, epi, y, residual, mask, ~mask,
                                adaptive=adaptive, epochs=epochs, patience=patience,
                                seed=seed + fold)
            rows.append(dict(fold=fold, n_fit=int(mask.sum()), n_validation=int((~mask).sum()),
                             objective=score, selected_epoch=model["epochs"]))
        cv[name] = dict(folds=rows, mean_objective=float(np.mean([r["objective"] for r in rows])))
    selected = min(cv, key=lambda name: cv[name]["mean_objective"])
    refit_epochs = max(1, int(np.median([r["selected_epoch"] for r in cv[selected]["folds"]])))
    model, _ = _fit(features, mu, epi, y, residual, np.ones(len(y), dtype=bool),
                    adaptive=selected == "adaptive_8_tanh", epochs=refit_epochs, seed=seed)
    return dict(schema=SCHEMA, levels=LEVELS.tolist(), objective_directions=DIRECTIONS.tolist(),
                objective_weights=[1/3] * 3, selected=selected, cv=cv, scale_model=model,
                n_calibration=len(y), n_latent_outbreaks=len(np.unique(groups)),
                calibration_groups=sorted(set(groups)), folds=folds.tolist(),
                provenance=bundle["provenance"], residual_cov=np.asarray(residual).tolist(),
                limitations="Three projection scores do not establish full joint calibration; "
                            "WIS minimization does not guarantee nominal coverage.")


def save_calibrator(path, calibrator):
    payload = dict(calibrator)
    payload["content_sha256"] = canonical_hash(calibrator)
    write_json(path, payload)


def load_calibrator(path):
    value = json.loads(Path(path).read_text())
    digest = value.pop("content_sha256")
    if canonical_hash(value) != digest:
        raise ValueError("calibrator content hash mismatch")
    if (value["schema"] != SCHEMA or value["levels"] != LEVELS.tolist()
            or value["objective_directions"] != DIRECTIONS.tolist()
            or value["objective_weights"] != [1/3] * 3):
        raise ValueError("unsupported calibrator schema or scoring rule")
    return value


def check_application(calibrator, bundle, *, test=False):
    validate_bundle(bundle, labeled=test)
    if bundle["provenance"]["predictor_id"] != calibrator["provenance"]["predictor_id"]:
        raise ValueError("bundle was produced by a different frozen predictor")
    if test:
        if bundle["provenance"]["role"] != "test":
            raise ValueError("independent evaluation requires a test-role bundle")
        require_disjoint(bundle["groups"], calibrator["calibration_groups"],
                         "test overlaps calibration")
        require_disjoint(bundle["groups"], calibrator["provenance"]["excluded_outbreak_ids"],
                         "test overlaps predictor fitting")
        calibration_record = calibrator["provenance"].get("simulation_record")
        if calibration_record is not None:
            test_record = bundle["provenance"].get("simulation_record")
            if (test_record is None
                    or test_record["simulation_contract"] != calibration_record["simulation_contract"]):
                raise ValueError("test simulator differs from the fitted calibration simulator")
            require_disjoint(test_record["simulation_seeds"], calibration_record["simulation_seeds"],
                             "test seeds overlap fitted calibration")


def wilson(inside):
    n = len(inside)
    p = float(np.mean(inside))
    z = NormalDist().inv_cdf(.975)
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center - half, center + half]


def diagnostics(y, mu, covariance, groups=None):
    """Coverage/WIS for projections; conditional tables, Wilson CIs, and event reliability.

    Wilson intervals require independent latent epidemics, so repeated redraws are
    rejected here. They may be used during grouped calibration, but not as extra
    independent test observations.
    """
    if groups is not None and len(np.unique(groups)) != len(groups):
        raise ValueError("test diagnostics require one observation per latent outbreak")
    target = y @ DIRECTIONS.T
    means, sd = project(mu, covariance)
    scores = wis_numpy(target, means, sd)

    def table(mask):
        result = {}
        for k, name in enumerate(NAMES):
            levels = []
            for level, z in zip(LEVELS, Z):
                inside = abs(target[mask, k] - means[mask, k]) <= z * sd[mask, k]
                levels.append(dict(nominal=float(level), coverage=float(inside.mean()),
                                   wilson95=wilson(inside),
                                   mean_width_log=float(np.mean(2 * z * sd[mask, k]))))
            result[name] = dict(n=int(mask.sum()), wis=float(scores[mask, k].mean()),
                                rmse_log=float(np.sqrt(np.mean((target[mask, k]-means[mask, k])**2))),
                                levels=levels)
        return result

    all_rows = np.ones(len(y), dtype=bool)
    out = dict(overall=table(all_rows), by_parameter={}, by_joint_cell=[], by_ratio_bin=[])
    for k, name in enumerate(NAMES[:2]):
        out["by_parameter"][name] = [dict(true_log_value=float(v),
                                              metrics=table(y[:, k] == v)) for v in np.unique(y[:, k])]
    for pair in np.unique(y, axis=0):
        mask = (y == pair).all(1)
        out["by_joint_cell"].append(dict(true_log_values=pair.tolist(), metrics=table(mask)))
    # Half-open bins; tied grid ratios never enter two bins.
    edges = np.unique(np.quantile(target[:, 2], np.linspace(0, 1, 11)))
    bins = np.searchsorted(edges[1:-1], target[:, 2], side="right")
    for b in np.unique(bins):
        mask = bins == b
        out["by_ratio_bin"].append(dict(log_ratio_min=float(target[mask, 2].min()),
                                        log_ratio_max=float(target[mask, 2].max()), metrics=table(mask)))
    p = probabilities(mu, covariance)
    event = target[:, 2] > 0
    # Equality is impossible under the continuous Gaussian model but occurs on a
    # fixed grid. Keep it as a separate stratum so diagonal cells are visible.
    reliability = []
    pbin = np.minimum((p * 10).astype(int), 9)
    for b in np.unique(pbin):
        mask = pbin == b
        reliability.append(dict(bin=int(b), n=int(mask.sum()), mean_probability=float(p[mask].mean()),
                                observed_frequency=float(event[mask].mean()), wilson95=wilson(event[mask])))
    out["probability"] = dict(brier=float(np.mean((p - event)**2)), reliability=reliability,
                              n_equal=int(np.sum(target[:, 2] == 0)),
                              equality_note="True pre=post cells are retained as event=false; "
                                            "grid-weighted reliability is design-specific.")
    return out


def probabilities(mu, covariance):
    means, sd = project(mu, covariance)
    return np.array([NormalDist().cdf(m / s) if s > 0 else float(m > 0)
                     for m, s in zip(means[:, 2], sd[:, 2])])


def evaluate(calibrator, bundle):
    check_application(calibrator, bundle, test=True)
    mu, cov = predict(calibrator, bundle["features"], bundle["mu"], bundle["epistemic_cov"])
    return dict(schema=SCHEMA, predictor_id=bundle["provenance"]["predictor_id"],
                n_test=len(mu), independent_test=True, means_unchanged=bool(np.array_equal(mu, bundle["mu"])),
                wis=diagnostics(bundle["y"], mu, cov, bundle["groups"]),
                temperature=diagnostics(bundle["y"], mu, bundle["temperature_cov"], bundle["groups"]),
                test_provenance=bundle["provenance"], limitations=calibrator["limitations"])


def prediction_summary(mu, cov):
    means, sd = project(mu, cov)
    z = NormalDist().inv_cdf(.975)
    return dict(mu_log=mu.tolist(), covariance_log=cov.tolist(),
                median=np.exp(means).tolist(), lower95=np.exp(means-z*sd).tolist(),
                upper95=np.exp(means+z*sd).tolist(), columns=list(NAMES),
                p_post_gt_pre=probabilities(mu, cov).tolist())
