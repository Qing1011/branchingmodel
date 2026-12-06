"""Fit WIS scale heads and evaluate fresh outbreaks with frozen GNN/BLR means.

Training: original encoder and BLR seeds <240 (unchanged).
Encoder checkpoint selection: seeds 240:270 (unchanged).
New scale fitting: grid seeds 270:285; scale validation: 285:300.
Evaluation: fresh outbreak seeds, disjoint from archived SA seeds.
The archived 95%-temperature baseline remains the reference comparator.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

HERE = (PACKAGE_ROOT / 'codes/sensitivity')
REPO = external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/_archive/branchingmodel-cleanup')
WORK = external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/_archive')
os.environ.setdefault("DEV", "cpu")
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/sensitivity')))
import sa_model as M
import fast_sim as F
import perturb as P
import wis_calibration as C

R_SET = ["0.025", "0.06", "0.1", "0.3", "0.6", "1.0", "2.0"]
ES_MAP = {"0.025": 1, "0.06": 999, "0.1": 1, "0.3": 3019,
          "0.6": 999, "1.0": 999, "2.0": 3009}
Z95 = 1.959963984540054


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


@torch.no_grad()
def extract(model, graphs, batch_size=16):
    model.eval()
    out = []
    for i, data in enumerate(DataLoader(graphs, batch_size=batch_size, shuffle=False)):
        data.x = torch.log1p(data.x)
        out.append(model.features(data).numpy())
        if (i + 1) % 100 == 0:
            log(f"encoded {(i + 1) * batch_size}/{len(graphs)} graphs")
    return np.concatenate(out)


def load_encoder(r, model_dir):
    model = M.GNNDet(49, 128).eval()
    model.load_state_dict(torch.load(model_dir / f"det_r-{r}.pt", map_location="cpu", weights_only=True))
    return model


def prepare(r, args):
    cache = args.out / f"features_r-{r}.npz"
    model = load_encoder(r, args.model_dir)
    if cache.exists():
        with np.load(cache) as saved:
            features, disp, seed, ei, ew = [saved[k] for k in ("features", "disp", "seed", "ei", "ew")]
        log(f"r={r}: loaded feature cache")
    else:
        log(f"r={r}: loading grid")
        graphs, disp, seed = M.dataio.load_dataset(r, log1p=False)
        ei, ew = graphs[0].edge_index.numpy(), graphs[0].edge_attr.numpy()
        features = extract(model, graphs)
        np.savez_compressed(cache, features=features, disp=disp, seed=seed, ei=ei, ew=ew)
        del graphs
        gc.collect()
        log(f"r={r}: saved feature cache")
    fit = seed < 240
    center, scale = features[fit].mean(0), features[fit].std(0) + 1e-8
    phi = np.column_stack([(features - center) / scale, np.ones(len(features))])
    m, ainv, alpha, beta = M.evidence_blr(phi[fit], np.log(disp[fit]))
    mu, var, epi = M._predict(phi, m, ainv, beta)
    old_hold = (seed >= 240) & (seed < 300)
    temperature = float(np.quantile(np.abs(np.log(disp[old_hold]) - mu[old_hold]) /
                                    np.sqrt(var[old_hold]), .95) / Z95)
    cfit, cval = (seed >= 270) & (seed < 285), (seed >= 285) & (seed < 300)
    fitted = {}
    diagnostics = {}
    for name, adaptive in (("wis_global", False), ("wis_adaptive", True)):
        calibrator, metadata = C.fit_scale(phi[:, :-1], mu, epi, np.log(disp), cfit, cval,
                                          initial_sd=1 / np.sqrt(beta), adaptive=adaptive)
        metadata["r_context"] = r
        torch.save(dict(state_dict=calibrator.state_dict(), metadata=metadata),
                   args.out / f"{name}_r-{r}.pt")
        fitted[name] = (calibrator, metadata)
        log(f"r={r} {name}: val WIS={metadata['best_val_wis']:.4f}, epoch={metadata['best_epoch']}")
        diagnostics[name] = metadata
    diagnostics["baseline"] = dict(temperature=temperature, noise=float(1 / np.sqrt(beta)),
        val_wis=float(C.wis_numpy(np.log(disp[cval]), mu[cval],
                                 temperature * np.sqrt(var[cval])).mean()))
    diagnostics["splits"] = dict(blr_fit="seed < 240", encoder_selection="240 <= seed < 270",
        wis_fit="270 <= seed < 285", wis_validation="285 <= seed < 300",
        true_r_not_an_inference_predictor=True, calibration_penalty=False)
    (args.out / f"fit_r-{r}.json").write_text(json.dumps(diagnostics, indent=2))
    # A separate held-out-grid table makes conditional behavior visible without pooling it away.
    grid_rows = []
    for j in np.flatnonzero(cval):
        row = dict(r_context=float(r), r_true=float(disp[j]), seed=int(seed[j]), mu=float(mu[j]),
                   sd_baseline=float(temperature * np.sqrt(var[j])))
        for name, (calibrator, metadata) in fitted.items():
            row[f"sd_{name}"] = float(C.predict_scale(calibrator, metadata, phi[j:j+1, :-1],
                                                     mu[j:j+1], epi[j:j+1])[0])
        grid_rows.append(row)
    write_csv(args.out / f"grid_validation_r-{r}.csv", grid_rows)
    state = dict(model=model, ei=torch.as_tensor(ei), ew=torch.as_tensor(ew), center=center,
                 scale=scale, m=m, ainv=ainv, beta=beta, temperature=temperature, fitted=fitted)
    return state


@torch.no_grad()
def predict(A, state):
    win = torch.from_numpy(np.log1p(A[:, 10:59].astype(np.float32)))
    d = Data(x=win, edge_index=state["ei"], edge_attr=state["ew"],
             batch=torch.zeros(A.shape[0], dtype=torch.long))
    f = state["model"].features(d).numpy()
    features = (f - state["center"]) / state["scale"]
    phi = np.column_stack([features, np.ones(len(features))])
    mu, var, epi = M._predict(phi, state["m"], state["ainv"], state["beta"])
    out = dict(mu=float(mu[0]), r_hat=float(np.exp(mu[0])), var=float(var[0]),
               sd_baseline=float(state["temperature"] * np.sqrt(var[0])))
    for name, (calibrator, metadata) in state["fitted"].items():
        out[f"sd_{name}"] = float(C.predict_scale(calibrator, metadata, features, mu, epi)[0])
    out.update({f"feature_{i}": float(features[0, i]) for i in range(features.shape[1])})
    return out


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(r, state, args):
    outfile = args.out / f"fresh_predictions_r-{r}.csv"
    if outfile.exists() and not args.overwrite:
        log(f"r={r}: fresh prediction file exists; not replacing it")
        return
    W = np.load(args.mobility).astype(np.float64)
    pop = np.loadtxt(args.population)
    Rt = np.loadtxt(args.rt_dir / f"Rt_array_r-{r}_{ES_MAP[r]}.csv")
    assert Rt.shape == (60, len(pop))
    rf = float(r)
    ptx = rf / (Rt + rf)
    di0, dp0 = F.precompute_dest(W)
    with ((PACKAGE_ROOT / 'data/sensitivity/historical_reference_predictions.csv')).open() as handle:
        archived = list(relocated_dict_reader(handle))
    forbidden = {int(x["es"]) for x in archived}
    # Gate the simulator/model wiring against an archived baseline outbreak.
    ref = next(x for x in archived if x["axis"] == "baseline" and float(x["r_true"]) == rf)
    A = F.simulate(60, len(pop), P.BASE_LOCS, P.BASE_SIZES.astype(int), rf, ptx, pop,
                   (3, 1, 5, 1), di0, dp0, int(ref["es"]))
    check = predict(A, state)
    assert abs(check["mu"] - float(ref["mu"])) < 5e-5, (r, check["mu"], ref["mu"])
    assert abs(check["sd_baseline"] - (np.log(float(ref["hi"])) -
                np.log(float(ref["lo"]))) / (2 * Z95)) < 5e-5
    log(f"r={r}: archived baseline reproduced; starting fresh evaluation")
    rows = []
    configs = [("baseline", 0., args.baseline_reps)]
    if not args.baseline_only:
        configs += [(axis, sigma, args.perturb_reps)
                    for axis in ("size", "split", "migrate", "migstruct")
                    for sigma in args.sigmas]
    used = set()
    for axis, sigma, reps in configs:
        key = f"wis-independent-eval-v1|{args.eval_tag}|{r}|{axis}|{sigma:.4f}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        start = time.monotonic()
        for rep in range(reps):
            sizes = P.BASE_SIZES.astype(int)
            di, dp = di0, dp0
            if axis == "size":
                sizes, _ = P.perturb_seed_size(P.BASE_SIZES, sigma, rng, mean_centered=True)
            elif axis == "split":
                sizes, _ = P.perturb_seed_split(P.BASE_SIZES, sigma, rng, mean_centered=True)
            elif axis in ("migrate", "migstruct"):
                fn = P.perturb_migration_rate if axis == "migrate" else P.perturb_migration_struct
                wp, _ = fn(W, sigma, rng, mean_centered=True)
                di, dp = F.precompute_dest(wp)
            es = int(rng.integers(10**8, 2**31 - 1))
            while es in forbidden or es in used:
                es = int(rng.integers(10**8, 2**31 - 1))
            used.add(es)
            A = F.simulate(60, len(pop), P.BASE_LOCS, sizes, rf, ptx, pop,
                           (3, 1, 5, 1), di, dp, es)
            out = predict(A, state)
            rows.append(dict(axis=axis, sigma=sigma, r_true=rf, rep=rep, es=es,
                             xsum=int(A.sum()), **out))
        write_csv(outfile, rows)
        log(f"r={r} {axis} sigma={sigma}: {reps} fresh outbreaks in {time.monotonic()-start:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rs", nargs="+", default=R_SET)
    parser.add_argument("--out", type=Path, default=(PACKAGE_ROOT / 'data/sensitivity/wis_calibration'))
    parser.add_argument("--model-dir", type=Path,
                        default=(PACKAGE_ROOT / 'data/baseline/checkpoints/fig5a'))
    parser.add_argument("--mobility", type=Path, default=external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/communications medicine review/item2_renewal/train_dgp_experiment_metapop/data/W_avg.npy'))
    parser.add_argument("--population", type=Path, default=(PACKAGE_ROOT / 'data/common/pop_new.csv'))
    parser.add_argument("--rt-dir", type=Path, default=(PACKAGE_ROOT / "data/inputs/original/test_nrr_output_pop/infered_Rtx"))
    parser.add_argument("--baseline-reps", type=int, default=None,
                        help="Explicit extra diagnostic replicates; no extra outbreaks by default")
    parser.add_argument("--perturb-reps", type=int, default=200,
                        help="Figure S5 uses 200 outbreaks per condition")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[.1, .25, .5])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-tag", default="main-v1")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Evaluate only fresh unperturbed outbreaks (default)")
    parser.add_argument("--include-perturbations", dest="baseline_only", action="store_false",
                        help="Also evaluate seeding and mobility perturbations")
    parser.set_defaults(baseline_only=True)
    args = parser.parse_args()
    if not args.baseline_only:
        if args.baseline_reps is None:
            args.baseline_reps = 200
        if args.baseline_reps != 200 or args.perturb_reps != 200:
            parser.error("The manuscript Figure S5 design requires 200 replicates per condition")
    if args.baseline_reps is not None and args.baseline_reps <= 0:
        parser.error("--baseline-reps must be positive when extra diagnostics are requested")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    (args.out / "run_config.json").write_text(json.dumps(manifest, indent=2))
    torch.set_num_threads(args.threads)
    for r in args.rs:
        start = time.monotonic()
        state = prepare(r, args)
        if not args.fit_only and args.baseline_reps is not None:
            evaluate(r, state, args)
        del state
        gc.collect()
        log(f"r={r}: finished in {time.monotonic()-start:.1f}s")


if __name__ == "__main__":
    main()
