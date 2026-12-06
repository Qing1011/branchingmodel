"""Source checks and frozen-head IO for the empirical joint WIS workflow."""
import json
import importlib
from pathlib import Path

import numpy as np

import joint_wis as W


HEAD_SCHEMA = "realworld-frozen-head-v1"
MANIFEST_SCHEMA = "realworld-wis-simulations-v1"


def freeze_head(*, sources, config, arrays, alpha, epi_median, heldout_r2, n_hold,
                training_ids, precision):
    return dict(schema=HEAD_SCHEMA, sources=sources, config=config,
                arrays={k: np.asarray(v).tolist() for k, v in arrays.items()},
                feature_dtype=str(np.asarray(arrays["mu_f"]).dtype),
                alpha=float(alpha), epi_median=float(epi_median),
                heldout_r2=list(heldout_r2), n_hold=int(n_hold),
                n_training=len(training_ids),
                training_outbreak_ids=sorted(set(training_ids)), precision=precision,
                observation_protocol=dict(training_feature_seed=1234, fresh_feature_seed=20261201,
                                          alpha_index=config.get("alpha_index") or "report"))


def read_head(path, checkpoint, mobility, precision):
    data = json.loads(Path(path).read_text())
    if data["schema"] != HEAD_SCHEMA:
        raise ValueError("unsupported frozen-head schema")
    expected = data.pop("predictor_id")
    if W.canonical_hash(data) != expected:
        raise ValueError("frozen predictor content hash mismatch")
    for key, path in (("checkpoint", checkpoint), ("mobility", mobility)):
        if W.sha256(path) != data["sources"][key]["sha256"]:
            raise ValueError(f"{key} differs from frozen predictor")
    if data["precision"] != precision:
        raise ValueError("device/precision differs from frozen feature extraction; use its original device")
    for module_name, digest in data["sources"].get("feature_code", {}).items():
        if W.sha256(importlib.import_module(module_name).__file__) != digest:
            raise ValueError(f"feature extraction code changed since predictor freeze: {module_name}")
    return data, expected


def save_head(path, head):
    identity = W.canonical_hash(head)
    W.write_json(path, dict(head, predictor_id=identity))
    return identity


def source(path):
    return dict(path=str(Path(path).resolve()), sha256=W.sha256(path))


def validate_simulations(manifest_path, head, path, role, groups):
    """Check recorded simulator identity, source files and disjoint RNG seeds.

    The manifest must be backed by generation records. This function checks its
    consistency; it cannot reconstruct missing historical simulator settings.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"simulation manifest needs schema={MANIFEST_SCHEMA}")
    for key in ("checkpoint", "mobility", "training"):
        if manifest["sources"][key]["sha256"] != head["sources"][key]["sha256"]:
            raise ValueError(f"simulation manifest {key} source mismatch")
    training = manifest["datasets"]["training"]
    current = manifest["datasets"][role]
    if current["sha256"] != W.sha256(path):
        raise ValueError(f"{role} dataset hash mismatch")
    if training["sha256"] != head["sources"]["training"]["sha256"]:
        raise ValueError("manifest training dataset hash mismatch")
    required = ("rt_timing", "mobility_timing", "dispersion_timing", "window_start",
                "t_window", "tau_r", "mobility_sha256", "rt_sha256", "generation_pmf_sha256",
                "seeding", "importation", "nuisances")
    contract = training["simulation_contract"]
    if any(key not in contract or contract[key] is None for key in required):
        raise ValueError("training simulation contract is incomplete; recover original generation records")
    if current["simulation_contract"] != contract:
        raise ValueError(f"{role} simulator differs from the encoder-training simulator")
    if contract["t_window"] != head["config"]["T"] or contract["tau_r"] != head["config"]["tau"]:
        raise ValueError("simulation window/changepoint differs from checkpoint")
    if contract["mobility_sha256"] != head["sources"]["mobility"]["sha256"]:
        raise ValueError("simulation mobility differs from encoder mobility")
    if current.get("previously_inspected") is not False:
        raise ValueError(f"{role} data must be declared previously uninspected")
    seeds = current["simulation_seeds"]
    training_seeds = training["simulation_seeds"]
    if (len(training_seeds) != head["n_training"]
            or len(set(training_seeds)) != len(training_seeds)):
        raise ValueError("training seed membership is incomplete or duplicated")
    if len(seeds) != len(groups) or len(set(seeds)) != len(seeds):
        raise ValueError("simulation seeds must be unique and align with dataset rows")
    W.require_disjoint(seeds, training_seeds, f"{role} seeds overlap training")
    if role == "test":
        W.require_disjoint(seeds, manifest["datasets"]["calibration"]["simulation_seeds"],
                           "test seeds overlap calibration")
    W.require_disjoint(groups, head["training_outbreak_ids"], f"{role} overlaps predictor fitting")
    return dict(manifest_sha256=W.sha256(manifest_path), dataset_sha256=current["sha256"],
                simulation_contract=contract, simulation_seeds=seeds)


def make_bundle(features, y, groups, head, predictor_id, role, simulation_record=None):
    a = {k: np.asarray(v, float) for k, v in head["arrays"].items()}
    dtype = np.dtype(head["feature_dtype"])
    # Legacy standardization happens in the encoder feature dtype before adding
    # the float64 bias column. Replaying it in float64 shifts frozen means slightly.
    standardized = ((np.asarray(features, dtype=dtype) - a["mu_f"].astype(dtype))
                    / a["sd_f"].astype(dtype))
    phi = np.column_stack([standardized, np.ones(len(features))])
    mu = a["a_aff"] + a["b_aff"] * (phi @ a["Mn"])
    leverage = np.einsum("ni,ij,nj->n", phi, a["Lam_inv"], phi)
    if np.min(leverage) < -1e-10:
        raise ValueError("negative Bayesian leverage")
    residual = a["Sigma"] * np.outer(a["b_aff"], a["b_aff"])
    epi = leverage[:, None, None] * residual
    temperature = ((1 + leverage)[:, None, None] * residual
                   * np.outer(a["T_cal"], a["T_cal"]))
    provenance = dict(predictor_id=predictor_id, role=role,
                      excluded_outbreak_ids=head["training_outbreak_ids"],
                      sources=head["sources"], precision=head["precision"],
                      simulation_record=simulation_record)
    bundle = dict(features=np.asarray(features, float), mu=mu, epistemic_cov=epi,
                  residual_cov=residual, temperature_cov=temperature, groups=np.asarray(groups),
                  leverage=leverage, provenance=provenance)
    if y is not None:
        bundle["y"] = np.asarray(y, float)
        for k, key in enumerate(("r_prior", "r_prior2")):
            prior = head["config"].get(key)
            if prior and (np.any(bundle["y"][:, k] < np.log(prior["r_lo"]) - 1e-6)
                          or np.any(bundle["y"][:, k] > np.log(prior["r_hi"]) + 1e-6)):
                raise ValueError(f"{role} labels lie outside checkpoint {key}")
    W.validate_bundle(bundle, labeled=y is not None)
    return bundle
