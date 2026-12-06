#!/usr/bin/env python3
"""
eval_two_phase.py — STAGE 2+3 for the TWO-PHASE model.  This is where R3-3 is answered.

`eval_jhu.py` is the single-`r` deliverable and is deliberately left untouched: it produced the
numbers now in the manuscript, and the safest way to add a second parameter is not to edit it.
This script reuses its encoder pass (`feats`) and standardisation, and
swaps the scalar BLR for the conjugate multivariate one (`evidence_blr_multi`), which keeps the
full 2x2 predictive covariance. The default temperature path is retained. The WIS
workflow exports a frozen head and fresh calibration predictions with
--wis-calibration-pt/--wis-export-dir, then applies saved --wis-head/--wis-calibrator
artifacts without refitting. See communications medicine review_R2/realworld_wis/README.md.

WHAT IT PRODUCES, in the order §10 says to read it:

  1. PER-PARAMETER HELD-OUT COVERAGE, r_pre and r_post separately, on the replicated 2-d grid.
     Coverage first, always: the width will improve and that is arithmetic, not evidence.
  2. COVERAGE OF THE RATIO.  A ratio CI that covers on average but fails in the tails cannot
     support P(r_post > r_pre), so this is reported by ratio decile as well as overall.
  3. P(r_post > r_pre) AND THE RATIO CI on the real JHU record — the R3-3 deliverable.
     ⚠ ALWAYS reported next to its PRIOR value.  That is 0.5 only when the two priors coincide;
     with r_post on a wider prior it is 0.586 at [0.025, 5] and 0.672 at [0.025, 20].  Quoting the
     posterior alone would overstate the evidence, so this script prints both and the shift.
  4. The variance split and the prior check, as in eval_jhu.

WHY THE JOINT COVARIANCE, measured rather than argued (`check_two_phase_head.py`): dropping the
off-diagonal makes the ratio sd 1.568x too large and turns 0.947 ratio coverage into 0.998.  Two
independent BLRs are badly miscalibrated on exactly the quantity R3-3 asks for.

    python eval_two_phase.py --ckpt models/det_tv_jhu56_r2.pt \
        --train-pt sim_out_2p/simulation_real_jhu56_train.pt \
        --test-pt  sim_out_2p/simulation_real_jhu56_test.pt \
        --A-pt sim_out_2p/A_t_jhu56.pt --k-obs 20 --real-jhu

★ ASYMMETRIC PRIORS.  r_post may be trained on a WIDER prior than r_pre (R_LO2/R_HI2; the
reasoning is in r_prior.py's second block).  Each parameter is truncated to its OWN support, and an
estimate landing within 21% of the log-span of its prior's top is flagged CENSORED — at the
saturation wall it is a lower bound, not an estimate.

⚠ --real-jhu reads the real record through impmodel, so run it from the `0_branching_model_review/`
parent or export PEI_ROOT/PEI_DATA.  The scored WINDOW is recorded in the JSON — a two-phase number
is meaningless without knowing which 56 days it is of (HANDOFF §9).
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import json
import os
import socket
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gnn_tv_det import TVGNNDet                                        # noqa: E402
from splits import auto_fit_hold                                       # noqa: E402
import obs_layer as OL                                                 # noqa: E402
import r_prior as RP                                                   # noqa: E402
import eval_jhu as EV                                                  # noqa: E402
import joint_wis as W                                                  # noqa: E402
import wis_workflow as WW                                              # noqa: E402

Z = 1.959963984540054
B_MAX = 21
# PER-PARAMETER PRIORS.  r_post may be wider than r_pre (r_prior.py's second block): the
# estimator saturates ~12-21% of the log-span below its prior top, and a post-lockdown r near 1.3
# would be CENSORED on [0.025, 2] — biasing P(r_post > r_pre) downward, i.e. against the finding.
# Truncation, sd_logr and the informativeness grade must therefore be done per parameter.
PRIORS = ((RP.R_LO, RP.R_HI), (RP.R_LO2, RP.R_HI2))
GRIDS = (RP.R_TEST, RP.R_TEST2)
NAMES = ("r_pre", "r_post")


def per_param_coverage(y_true, mu_c, sd_c, grid_vals, k):
    """Coverage of parameter `k`'s marginal interval, tabulated by that parameter's true value."""
    rows = []
    for v in grid_vals:
        sel = np.isclose(np.exp(y_true[:, k]), v, rtol=1e-6)
        if not sel.any():
            continue
        lo, hi = mu_c[sel, k] - Z * sd_c[sel, k], mu_c[sel, k] + Z * sd_c[sel, k]
        inside = (y_true[sel, k] >= lo) & (y_true[sel, k] <= hi)
        rows.append({"r": float(v), "n": int(sel.sum()), "coverage": float(inside.mean()),
                     "width_fold": float(np.exp(np.median(hi - lo))),
                     "bias_logr": float(np.mean(mu_c[sel, k] - y_true[sel, k])),
                     "pred_median_r": float(np.exp(np.median(mu_c[sel, k])))})
    return rows


def main():
    ap = argparse.ArgumentParser("Two-phase Laplace + per-parameter coverage + P(r_post > r_pre)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-pt", default=None, help="required when fitting a new head")
    ap.add_argument("--test-pt", default=None, help="replicated 2-d grid — required for coverage")
    ap.add_argument("--A-pt", required=True)
    ap.add_argument("--k-obs", type=int, default=20)
    ap.add_argument("--real-jhu", action="store_true")
    ap.add_argument("--real-alpha", type=float, default=None)
    ap.add_argument("--allow-prior-mismatch", action="store_true")
    ap.add_argument("--diag-temperature", action="store_true",
                    help="calibrate each margin with its own temperature (D S D). §6's escalation "
                         "path when a single scalar T leaves the two margins split.")
    ap.add_argument("--wis-export-dir", help="export frozen predictor/prediction bundles here")
    ap.add_argument("--wis-calibration-pt", help="fresh calibration dataset; export only, no test/real scoring")
    ap.add_argument("--wis-source-manifest", help="audited simulator/seed manifest for fresh datasets")
    ap.add_argument("--wis-head", help="saved frozen_head.json; bypasses all BLR/mean refitting")
    ap.add_argument("--wis-freeze-head-only", action="store_true", help="freeze predictor before fresh ensembles finish")
    ap.add_argument("--wis-calibrator", help="frozen joint WIS JSON from realworld_wis/code/run.py fit")
    ap.add_argument("--wis-test-report", help="matching independent-test report required for WIS real inference")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp-bfloat16", action="store_true",
                    help="use bfloat16 autocast on CUDA or MPS, matching the manuscript's original feature precision")
    ap.add_argument("--torch-threads", type=int, default=None)
    args = ap.parse_args()
    if args.torch_threads is not None:
        if args.torch_threads < 1:
            ap.error("--torch-threads must be positive")
        torch.set_num_threads(args.torch_threads)
    wis_mode = bool(args.wis_export_dir or args.wis_head or args.wis_calibrator
                    or args.wis_calibration_pt or args.wis_freeze_head_only)
    if not args.train_pt and not args.wis_head:
        ap.error("--train-pt is required unless --wis-head supplies the frozen predictor")
    if args.wis_calibrator and not args.wis_head:
        ap.error("--wis-calibrator requires its --wis-head; predictor refitting is disabled")
    if args.wis_head and not args.wis_calibrator and not args.wis_calibration_pt:
        ap.error("--wis-head requires --wis-calibrator or --wis-calibration-pt")
    if args.wis_freeze_head_only and (not args.wis_export_dir or args.wis_head
                                    or args.wis_calibrator or args.wis_calibration_pt
                                    or args.test_pt or args.real_jhu):
        ap.error("--wis-freeze-head-only needs a new --wis-export-dir and no calibration/test/real scoring")
    if args.wis_calibration_pt and (not args.wis_export_dir or args.wis_calibrator):
        ap.error("--wis-calibration-pt requires --wis-export-dir and a new predictor")
    if args.wis_calibration_pt and (args.test_pt or args.real_jhu):
        ap.error("export calibration first; score final test/real data after fitting and freezing WIS")
    if wis_mode and (args.wis_calibration_pt or args.test_pt) and not args.wis_source_manifest:
        ap.error("fresh calibration/test datasets require --wis-source-manifest")
    if args.wis_calibrator and args.real_jhu and not args.wis_test_report:
        ap.error("real inference requires a matching --wis-test-report from independent evaluation")
    if wis_mode and args.allow_prior_mismatch:
        ap.error("WIS workflow requires the checkpoint's actual priors")
    if wis_mode and (args.real_alpha is not None or os.environ.get("TWO_PHASE_REAL_SCALAR", "1") != "1"):
        ap.error("WIS workflow uses the checkpoint's ascertainment and scalar real-record normalization")
    if wis_mode and args.diag_temperature and args.wis_head:
        ap.error("temperature reference is already frozen in --wis-head")
    if wis_mode and not args.wis_calibrator and not args.wis_calibration_pt and not args.wis_freeze_head_only:
        ap.error("a new WIS export requires --wis-calibration-pt")
    export_dir = Path(args.wis_export_dir) if args.wis_export_dir else None
    if export_dir:
        for filename in ("frozen_head.json", "calibration.npz", "test.npz", "real.npz"):
            if (export_dir / filename).exists():
                ap.error(f"{export_dir / filename} already exists; use a new export directory")
        export_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = args.out_dir or (str(export_dir) if export_dir else
        (str(Path(HERE).parents[2] / "communications medicine review_R2/realworld_wis/results")
         if wis_mode else os.path.join(HERE, "results")))
    stem = args.out_name or EV.out_stem(args.ckpt).replace("eval_", "eval2p_")
    if wis_mode and args.out_name is None:
        stem += "_wis" if args.wis_calibrator else "_wis_export"
    out_json = os.path.join(args.out_dir, f"{stem}.json")
    if wis_mode and os.path.exists(out_json):
        ap.error(f"{out_json} already exists; use a new output name")

    dev = EV.get_device(args.device)
    if args.amp_bfloat16 and not dev.startswith(("cuda", "mps")):
        ap.error("--amp-bfloat16 requires a CUDA or MPS GPU")
    use_amp = args.amp_bfloat16 or (dev.startswith("cuda") and torch.cuda.is_bf16_supported())
    amp_device = "cuda" if dev.startswith("cuda") else "mps"
    amp_ctx = (lambda: torch.autocast(amp_device, dtype=torch.bfloat16)) if use_amp else nullcontext
    os.makedirs(args.out_dir, exist_ok=True)
    precision = dict(device=dev, amp=use_amp, torch_version=str(torch.__version__),
                     numpy_version=str(np.__version__),
                     torch_threads=torch.get_num_threads())
    head, predictor_id, wis_calibrator = None, None, None
    if args.wis_head:
        head, predictor_id = WW.read_head(args.wis_head, args.ckpt, args.A_pt, precision)
        if args.wis_calibrator:
            wis_calibrator = W.load_calibrator(args.wis_calibrator)
            if wis_calibrator["provenance"]["predictor_id"] != predictor_id:
                raise ValueError("WIS calibrator belongs to a different frozen predictor")
        if args.real_jhu:
            test_report = relocated_json_loads(Path(args.wis_test_report).read_text())
            if (test_report.get("calibrator_sha256") != W.sha256(args.wis_calibrator)
                    or test_report.get("predictor_id") != predictor_id
                    or test_report.get("independent_test") is not True):
                raise ValueError("independent-test report does not match this calibrator and head")

    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    d_out = int(cfg.get("out_dim", 1))
    if d_out != 2:
        raise SystemExit(f"[2p] ✖ this checkpoint has out_dim={d_out}; eval_two_phase.py needs a "
                         f"2-output (two-phase) model. For the single-r model use eval_jhu.py.")
    T_WIN = int(cfg["T"])
    TAU = cfg.get("tau")
    print(f"[2p] ckpt ep={ckpt.get('epoch')} valMSE={ckpt.get('best_val_mse'):.4f} "
          f"T_window={T_WIN} tau={TAU} | dev={dev}", flush=True)
    print(f"[2p] r_pre  prior: {RP.describe()}", flush=True)
    print(f"[2p] {RP.describe2()}", flush=True)
    prior_p = RP.prior_p_greater()
    # BOTH priors must match the checkpoint — an asymmetric run scored against symmetric priors
    # would truncate r_post to the wrong support AND compare its P against the wrong reference.
    for key, (lo, hi), nm in (("r_prior", PRIORS[0], "r_pre"), ("r_prior2", PRIORS[1], "r_post")):
        ck = cfg.get(key)
        if wis_mode and not ck:
            raise ValueError(f"WIS source audit requires checkpoint {key} metadata")
        if ck and (abs(ck["r_lo"] - lo) > 1e-9 or abs(ck["r_hi"] - hi) > 1e-9):
            msg = (f"PRIOR MISMATCH on {nm}: checkpoint trained on [{ck['r_lo']:g}, "
                   f"{ck['r_hi']:g}], this shell resolves [{lo:g}, {hi:g}]. "
                   f"Export R_LO/R_HI (and R_LO2/R_HI2) and re-run.")
            if not args.allow_prior_mismatch:
                raise SystemExit("[2p] ✖ " + msg)
            print("[2p] ⚠ " + msg, flush=True)

    model = TVGNNDet(h1=cfg["h1"], h2=cfg["h2"], h3=cfg["h3"], dropout=cfg["dropout"],
                     agg=cfg["agg"], gcn_normalize=cfg["gcn_normalize"],
                     add_self_loops=cfg["add_self_loops"], post_norm=cfg["post_norm"],
                     time_split=cfg.get("time_split") or (), feat_dim=int(cfg.get("feat_dim", 8)),
                     out_dim=d_out).to(dev)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    A = torch.load(args.A_pt, map_location="cpu").to(dev)
    T, N, _ = A.shape
    if T != T_WIN:
        raise SystemExit(f"[2p] ✖ A has T={T} but the checkpoint scores a {T_WIN}-day window. "
                         f"A_t must be regenerated for the two-phase run — it is NOT reusable "
                         f"across window lengths (TWO_PHASE_PLAN §1.2).")
    TT = cfg["TT"]
    # REBUILD THE TRAINING-TIME ALPHA FROM THE CHECKPOINT (2026-08-24) — never from a flag.
    a_stored = OL.effective_alpha(cfg.get("alpha_fixed"), cfg.get("alpha_range"))
    a_ratio = OL.phase_alpha_ratio(cfg.get("alpha_pre"), cfg.get("alpha_post"), a_stored,
                                   T_WIN, cfg.get("tau"))
    # FOLLOW THE CHECKPOINT, NOT THE CURRENT DEFAULT (2026-09-10, PLAN §5h-11).  obs_layer now
    # indexes the ramp by INFECTION day; every two-alpha checkpoint trained before 2026-09-10 used
    # REPORT day.  A missing key therefore means "report" — evaluating an old checkpoint under the
    # new convention would rebuild a different observation model than it was trained on, silently.
    # A checkpoint without the stamp predates 2026-09-10 and used REPORT day — which is also the
    # DEFAULT again since the convention was settled that evening (PLAN §5h-14), so the fallback and
    # the default now agree.  Only the two `_ixinfection` cluster arms carry "infection".
    _aidx = cfg.get("alpha_index") or "report"
    if a_ratio is not None:
        print(f"[2p] alpha ramp indexed by {_aidx.upper()} day"
              + ("" if cfg.get("alpha_index") else "  (inferred: checkpoint predates the stamp)"))
    observe = OL.torch_layer(B=B_MAX, T=T_WIN, TT=TT, alpha_ratio=a_ratio, alpha_index=_aidx)
    a_eff = args.real_alpha if args.real_alpha is not None else a_stored
    if a_ratio is not None:
        if args.real_alpha is not None:
            raise SystemExit("[2p] ✖ --real-alpha is a SCALAR override and this checkpoint was "
                             "trained with a two-alpha ramp (alpha_pre=%s, alpha_post=%s). Using "
                             "it would put the real record on a different scale from every "
                             "training input. Drop the flag." % (cfg.get("alpha_pre"),
                                                                 cfg.get("alpha_post")))
        # THE REAL RECORD IS NORMALISED BY THE SCALAR STORED ALPHA — decided by measurement,
        # 2026-09-07 (branching_core PLAN.md §5g; submit_scalar_norm_test.sh).
        #
        # WHY.  `torch_layer` returns log1p(o / a_stored) with the ramp applied to the Poisson MEAN,
        # so a training input is log1p(ratio_t * lambda) and the phase-1 suppression stays VISIBLE.
        # For the real record JHU_t = alpha_t * Inf_t, so the matching input is
        # log1p(ratio_t * JHU_t / alpha_t) = log1p(JHU_t / a_stored) for both phases — the scalar.
        # Dividing by the per-day vector instead (this file's behaviour until 2026-09-07) made the
        # real phase 1 brighter than any training input by a_stored/alpha_pre (1.5x in counts at
        # 0.08/0.12) and pushed the record off the manifold.
        #
        # MEASURED on jhu56_seedc_x0227_m10_tau0_a008_012, same checkpoint, same data:
        #     per-day  OOD 6.5x   r_pre 0.020 (below the prior floor)   r_post 0.527   P 0.999
        #     scalar   OOD 2.6x   r_pre 0.041 [0.025, 0.099]            r_post 0.361   P 0.978
        # The OOD ratio fell to the flat-alpha arm's level (2.9x) and r_pre landed where the flat
        # arm reads it (0.037) — the alpha_pre sensitivity of PLAN §5f was the normalisation.
        #
        # TWO_PHASE_REAL_SCALAR=0 reproduces the old per-day read (history / the diff in
        # submit_scalar_norm_test.sh only).  Every eval2p_*.json of a two-alpha checkpoint written
        # BEFORE 2026-09-07 used the per-day path and must be re-read.
        if os.environ.get("TWO_PHASE_REAL_SCALAR", "1") == "1":
            a_real = None                       # -> _den = a_eff = the scalar stored alpha
            print(f"[2p] TWO-ALPHA ckpt: real record normalised by the SCALAR stored alpha "
                  f"{a_eff:.5f} (training ramp pre={cfg.get('alpha_pre')} post={cfg.get('alpha_post')}, "
                  f"tau={cfg.get('tau')}) — the convention since 2026-09-07, PLAN §5g.")
        else:
            a_real = (a_ratio * a_stored).astype("float32")
            print(f"[2p] ⚠⚠ TWO_PHASE_REAL_SCALAR=0: real record normalised PER-DAY, pre={a_real[0]:.5f} "
                  f"post={a_real[-1]:.5f} (tau={cfg.get('tau')}).  THIS IS THE RETIRED PRE-2026-09-07 "
                  f"PATH, kept only to reproduce old reads — it displaces the record (PLAN §5g).")
    else:
        a_real = None


    if head is None:
        t0 = time.time()
        Xtr, ytr, atr = EV.load_set(args.train_pt, cfg)
        ytr = np.atleast_2d(ytr) if ytr.ndim > 1 else ytr
        if ytr.ndim == 1:
            raise SystemExit("[2p] ✖ the train set carries a 1-d label; rebuild with build_pt.py "
                             "from a labels.csv that has r_post.")
        fit, hold = auto_fit_hold(ytr[:, 0], tag="2p")
        Ftr = EV.feats(model, Xtr, atr, np.arange(len(Xtr)), A, dev, observe, amp_ctx, seed=1234)
        mu_f, sd_f = Ftr[fit].mean(0), Ftr[fit].std(0) + 1e-8
        def std(F):
            return np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])

        Mn, Lam_inv, alpha_h, Sigma = EV.evidence_blr_multi(std(Ftr[fit]), ytr[fit])
        mu_h, cov_h, epi_h = EV.predict_multi(std(Ftr[hold]), Mn, Lam_inv, Sigma)
        yh = ytr[hold]
        # TWO_PHASE_PLAN §10 gate 6 is `ood_ratio < 10`, and until 2026-08-15 this file computed the
        # epistemic term phi' Lam^-1 phi and threw it away at both sites — so the gate could not be read
        # on the two-phase run at all, and there is no fallback: eval_jhu.py (which does emit it) hard-
        # refuses an out_dim=2 checkpoint. The ratio is the ONLY check that fixing all six nuisances to
        # the §5j scenario is not costing us — it asks whether the real window sits inside the training
        # distribution the encoder actually saw (gen_dataset_jhu.py's header makes this the price of the
        # fixed-nuisance design). Same definition and the same wording as eval_jhu.py:404/:542.
        epi_med = float(np.median(epi_h))

        # per-parameter affine bias correction, then a temperature — the eval_jhu recipe, per output
        a_aff, b_aff = np.zeros(d_out), np.ones(d_out)
        for k in range(d_out):
            b, a = np.polyfit(mu_h[:, k], yh[:, k], 1)
            r2 = 1.0 - np.var(yh[:, k] - (a + b * mu_h[:, k])) / max(np.var(yh[:, k]), 1e-12)
            if b > 0.05 and r2 > 0.0:
                a_aff[k], b_aff[k] = a, b
            else:
                print(f"[2p] ⚠ affine recalibration DISABLED for {NAMES[k]} "
                      f"(slope {b:.3f}, R2 {r2:.3f})", flush=True)
        mu_hc = a_aff + b_aff * mu_h
        sd_h = np.sqrt(np.stack([cov_h[:, k, k] for k in range(d_out)], 1)) * np.abs(b_aff)
        if args.diag_temperature:
            T_cal = np.array([float(np.quantile(np.abs(yh[:, k] - mu_hc[:, k]) / sd_h[:, k], 0.95) / Z)
                              for k in range(d_out)])
        else:
            T_cal = np.full(d_out, float(np.quantile(
                np.abs((yh - mu_hc) / sd_h).ravel(), 0.95) / Z))
        print(f"[2p] BLR alpha={alpha_h:.4g} | Sigma=\n{np.round(Sigma, 4)}\n"
              f"[2p] noise correlation rho = {Sigma[0,1]/np.sqrt(Sigma[0,0]*Sigma[1,1]):+.3f} "
              f"| T_cal={np.round(T_cal, 3)} | affine a={np.round(a_aff,3)} b={np.round(b_aff,3)} "
              f"| {time.time()-t0:.0f}s", flush=True)

        heldout_r2 = [float(1.0 - np.var(yh[:, k] - mu_hc[:, k]) / np.var(yh[:, k]))
                      for k in range(d_out)]
        n_hold = len(hold)
        if wis_mode:
            training_ids = W.outbreak_ids(Xtr)
            sources = {k: WW.source(path) for k, path in
                       (("checkpoint", args.ckpt), ("mobility", args.A_pt), ("training", args.train_pt))}
            sources["feature_code"] = {module.__name__: W.sha256(module.__file__) for module in
                (EV, OL, WW, sys.modules[TVGNNDet.__module__], sys.modules[type(model).__module__])}
            head = WW.freeze_head(sources=sources, config=cfg,
                arrays=dict(mu_f=mu_f, sd_f=sd_f, Mn=Mn, Lam_inv=Lam_inv, Sigma=Sigma,
                            a_aff=a_aff, b_aff=b_aff, T_cal=T_cal),
                alpha=alpha_h, epi_median=epi_med, heldout_r2=heldout_r2, n_hold=n_hold,
                training_ids=training_ids, precision=precision)
            predictor_id = WW.save_head(export_dir / "frozen_head.json", head)
    else:
        arrays = {k: np.asarray(v, float) for k, v in head["arrays"].items()}
        mu_f, sd_f, Mn, Lam_inv, Sigma, a_aff, b_aff, T_cal = [arrays[k] for k in
            ("mu_f", "sd_f", "Mn", "Lam_inv", "Sigma", "a_aff", "b_aff", "T_cal")]
        alpha_h, epi_med = head["alpha"], head["epi_median"]
        heldout_r2, n_hold = head["heldout_r2"], head["n_hold"]
        print(f"[2p] loaded frozen predictor {predictor_id[:12]}"
              + (" and WIS calibrator" if wis_calibrator else " for calibration export"), flush=True)

    def std(F):
        return np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])

    def calibrated(F):
        """-> (mean_corrected (n,d), cov_corrected (n,d,d), epistemic (n,))."""
        if wis_calibrator is not None:
            bundle = WW.make_bundle(F, None, np.arange(len(F)).astype(str),
                                    head, predictor_id, "prediction")
            m, c = W.predict(wis_calibrator, F, bundle["mu"], bundle["epistemic_cov"])
            return m, c, bundle["leverage"]
        m, c, e = EV.predict_multi(std(F), Mn, Lam_inv, Sigma, T_cal=T_cal * np.abs(b_aff))
        return a_aff + b_aff * m, c, e

    res = {"run": {"host": socket.gethostname(), "device": dev, "amp": use_amp,
                   "ckpt": os.path.abspath(args.ckpt), "T_window": T_WIN, "tau": TAU},
           "prior": {"r_pre": {"r_lo": PRIORS[0][0], "r_hi": PRIORS[0][1],
                               "sd_logr": float(RP.PRIOR_SD_LOGR)},
                     "r_post": {"r_lo": PRIORS[1][0], "r_hi": PRIORS[1][1],
                                "sd_logr": float(RP.PRIOR_SD_LOGR2)},
                     "asymmetric": bool(RP.ASYMMETRIC),
                     "prior_p_post_gt_pre": prior_p},
           "blr": {"alpha": float(alpha_h), "epi_median": epi_med, "Sigma": Sigma.tolist(),
                   "rho": float(Sigma[0, 1] / np.sqrt(Sigma[0, 0] * Sigma[1, 1])),
                   "T_cal": T_cal.tolist(), "a": a_aff.tolist(), "b": b_aff.tolist()},
           "heldout": {"r2": dict(zip(NAMES, heldout_r2)), "n": int(n_hold)}}
    print(f"[2p] held-out R2: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, heldout_r2)),
          flush=True)

    if wis_mode:
        res["uncertainty"] = dict(method="joint_wis" if wis_calibrator else "temperature_export",
                                   predictor_id=predictor_id,
                                   frozen_head=str(Path(args.wis_head).resolve()) if args.wis_head
                                               else str((export_dir / "frozen_head.json").resolve()))
        if args.wis_calibrator:
            res["uncertainty"].update(calibrator_sha256=W.sha256(args.wis_calibrator),
                                       levels=W.LEVELS.tolist(), limitations=wis_calibrator["limitations"])
        if args.wis_calibration_pt:
            Xcal, ycal, acal = EV.load_set(args.wis_calibration_pt, cfg)
            groups = W.outbreak_ids(Xcal)
            record = WW.validate_simulations(args.wis_source_manifest, head,
                                              args.wis_calibration_pt, "calibration", groups)
            record["observation_seed"] = head["observation_protocol"]["fresh_feature_seed"]
            Fcal = EV.feats(model, Xcal, acal, np.arange(len(Xcal)), A, dev, observe,
                            amp_ctx, seed=head["observation_protocol"]["fresh_feature_seed"])
            bundle = WW.make_bundle(Fcal, ycal, groups, head, predictor_id, "calibration", record)
            W.save_bundle(export_dir / "calibration.npz", bundle)
            res["uncertainty"]["calibration_bundle"] = str((export_dir / "calibration.npz").resolve())
            print(f"[2p] exported {len(ycal)} fresh calibration predictions; predictor frozen", flush=True)


    if args.test_pt:
        Xte, yte, ate = EV.load_set(args.test_pt, cfg)
        record = None
        if wis_mode:
            groups = W.outbreak_ids(Xte)
            record = WW.validate_simulations(args.wis_source_manifest, head, args.test_pt, "test", groups)
            # Both the latent epidemic and the reporting redraw must be
            # independent of calibration. Use a distinct stream for the test.
            record["observation_seed"] = head["observation_protocol"]["fresh_feature_seed"] + 1
            W.require_disjoint(groups, wis_calibrator["calibration_groups"], "test overlaps calibration")
        Fte = EV.feats(model, Xte, ate, np.arange(len(Xte)), A, dev, observe, amp_ctx,
                      seed=record["observation_seed"] if wis_mode else 99)
        mu_c, cov_c, _ = calibrated(Fte)
        if wis_mode:
            bundle = WW.make_bundle(Fte, yte, groups, head, predictor_id, "test", record)
            report = W.evaluate(wis_calibrator, bundle)
            report["calibrator_sha256"] = W.sha256(args.wis_calibrator)
            if export_dir:
                W.save_bundle(export_dir / "test.npz", bundle)
                report["test_bundle_sha256"] = W.sha256(export_dir / "test.npz")
            report_path = Path(args.out_dir) / f"{stem}_independent_test.json"
            W.write_json(report_path, report)
            res["wis_independent_test_report"] = str(report_path.resolve())
        sd_c = np.sqrt(np.stack([cov_c[:, k, k] for k in range(d_out)], 1))
        res["coverage"] = {}
        print("\n[2p] === per-parameter coverage (§10 gate 2) ===")
        for k, nm in enumerate(NAMES):
            rows = per_param_coverage(yte, mu_c, sd_c, sorted(GRIDS[k]), k)
            res["coverage"][nm] = rows
            print(f"  {nm}:")
            for row in rows:
                flag = "" if row["coverage"] >= 0.95 else "   <-- BELOW NOMINAL"
                print(f"    r={row['r']:<7.4g} n={row['n']:<5d} cov={row['coverage']:.3f} "
                      f"width x{row['width_fold']:.0f}{flag}")
        inside_all = [float(np.mean(np.abs(yte[:, k] - mu_c[:, k]) <= Z * sd_c[:, k]))
                      for k in range(d_out)]
        res["coverage_overall"] = dict(zip(NAMES, inside_all))
        print("  overall: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, inside_all)))


        mu_d, sd_d = EV.contrast(mu_c, cov_c)
        true_d = yte[:, 1] - yte[:, 0]
        inside = np.abs(true_d - mu_d) <= Z * sd_d
        dec = np.quantile(true_d, np.linspace(0, 1, 11))
        by_dec = []
        for i in range(10):
            sel = (true_d >= dec[i]) & ((true_d <= dec[i + 1]) if i == 9 else (true_d < dec[i + 1]))
            if sel.sum():
                by_dec.append({"lo_ratio": float(np.exp(dec[i])),
                               "hi_ratio": float(np.exp(dec[i + 1])),
                               "n": int(sel.sum()), "coverage": float(inside[sel].mean())})
        res["ratio"] = {"coverage": float(inside.mean()), "by_decile": by_dec,
                        "median_width_fold": float(np.exp(np.median(2 * Z * sd_d)))}
        print(f"\n[2p] === ratio coverage (§10 gate 3): {inside.mean():.3f} ===")
        for b in by_dec:
            flag = "" if b["coverage"] >= 0.93 else "   <-- weak in this decile"
            print(f"    ratio in [{b['lo_ratio']:.3g}, {b['hi_ratio']:.3g}]  n={b['n']:<5d} "
                  f"cov={b['coverage']:.3f}{flag}")


    if args.real_jhu:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pei_comparison"))
        import impmodel as IL
        # widen the target to the model's window — load_all defaults to 21 days
        real_D = IL.load_all(T_window=T_WIN)
        obs_real = real_D["obs"]
        if obs_real.shape[1] != T_WIN:
            raise SystemExit(
                f"[2p] ✖ the real record is {obs_real.shape[1]} days but the model scores "
                f"{T_WIN}. impmodel.load_all() reads a T={IL.T}-day window; the two-phase run "
                f"needs it widened to {T_WIN} with the SAME anchor rule phase 1 used, or the two "
                f"phases are not comparable (TWO_PHASE_PLAN §3).")
        # (N, T) / (T,) broadcasts along the DAY axis — the axis obs_matrix indexes alpha by.
        _den = a_eff if a_real is None else torch.from_numpy(a_real)
        xr = torch.log1p(torch.from_numpy(obs_real.astype(np.float32)) / _den)
        with torch.no_grad(), amp_ctx():
            Fr = model.features([xr.to(dev)], A).float().cpu().numpy()
        mu_r, cov_r, epi_r = calibrated(Fr)
        if wis_mode:
            real_bundle = WW.make_bundle(Fr, None, W.outbreak_ids(obs_real[None, ...]),
                                          head, predictor_id, "real")
            real_bundle["provenance"].update(window_start=str(real_D["window_start"]),
                                              observation_sha256=real_bundle["groups"][0],
                                              real_alpha=float(a_eff),
                                              normalisation="per_day" if a_real is not None else "scalar")
            if export_dir:
                W.save_bundle(export_dir / "real.npz", real_bundle)
        sd_r = np.sqrt(np.array([cov_r[0, k, k] for k in range(d_out)]))
        mu_dr, sd_dr = EV.contrast(mu_r, cov_r)
        p_gt = float(EV.prob_greater(mu_r, cov_r)[0])

        ood = float(epi_r[0] / max(epi_med, 1e-12))
        # 2026-09-09 audit: STAMP WHICH NORMALISATION PRODUCED THIS READ.  Until now a per-day
        # JSON and a scalar JSON were indistinguishable by inspection, so a pre-2026-09-07 read
        # could be quoted beside a corrected one without anything flagging it (PLAN §5g).
        # "scalar" = JHU / stored alpha, the convention since 2026-09-07 and the only correct one.
        # "per_day" = the retired path, reachable only via TWO_PHASE_REAL_SCALAR=0.
        # "single_alpha" = the checkpoint carries no ramp, so the two are identical by construction.
        _norm = ("single_alpha" if a_ratio is None
                 else ("per_day" if a_real is not None else "scalar"))
        real = {"epistemic": float(epi_r[0]), "epi_median": epi_med, "ood_ratio": ood,
                "real_normalisation": _norm, "alpha_index": _aidx,
                "alpha_pre": cfg.get("alpha_pre"), "alpha_post": cfg.get("alpha_post"),
                "alpha": a_eff, "jhu_cases": float(obs_real.sum()),
                "jhu_counties": int((obs_real.sum(1) > 0).sum()),
                "window_start": real_D["window_start"], "window_offset": real_D["window_offset"]}
        for k, nm in enumerate(NAMES):
            p_lo, p_hi = PRIORS[k]                       # each parameter truncates to ITS OWN prior
            lo, hi = float(np.exp(mu_r[0, k] - Z * sd_r[k])), float(np.exp(mu_r[0, k] + Z * sd_r[k]))
            med = float(np.exp(mu_r[0, k]))
            real[nm] = {"median": med, "ci": [lo, hi], "prior": [p_lo, p_hi],
                        "ci_truncated_to_prior": [max(lo, p_lo), min(hi, p_hi)],
                        "outside_prior": bool(hi > p_hi or lo < p_lo),
                        # the saturation wall sits ~12-21% of the log-span below the prior top;
                        # an estimate above it is censored, not measured
                        "near_saturation": bool(np.log(med) > np.log(p_hi)
                                                - 0.21 * (np.log(p_hi) - np.log(p_lo)))}
        real["ratio"] = {"median": float(np.exp(mu_dr[0])),
                         "ci": [float(np.exp(mu_dr[0] - Z * sd_dr[0])),
                                float(np.exp(mu_dr[0] + Z * sd_dr[0]))]}
        real["p_post_gt_pre"] = p_gt
        real["p_post_gt_pre_prior"] = prior_p
        real["p_post_gt_pre_shift"] = p_gt - prior_p
        res["real"] = real
        if wis_mode:
            real["joint_wis"] = W.prediction_summary(mu_r, cov_r)
            real["wis_test_report_sha256"] = W.sha256(args.wis_test_report)

        print(f"\n[2p] === THE R3-3 DELIVERABLE (real record, {real['jhu_cases']:.0f} cases / "
              f"{real['jhu_counties']} counties, window {real['window_start']}) ===")
        for nm in NAMES:
            t = real[nm]
            bounds = t["ci"] if wis_mode else t["ci_truncated_to_prior"]
            label = "WIS, untruncated" if wis_mode else "truncated to prior"
            print(f"  {nm:6s} median {t['median']:.3f}  95% CI ({label}) "
                  f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"
                  + ("   <-- raw bound leaves the prior" if t["outside_prior"] else "")
                  + ("\n         ⚠ CENSORED: the median is within 21% of the prior top, i.e. at "
                     "the saturation wall — report it as a lower bound, not an estimate"
                     if t["near_saturation"] else ""))
        print(f"  ratio r_post/r_pre  median {real['ratio']['median']:.3f}  "
              f"95% CI [{real['ratio']['ci'][0]:.3f}, {real['ratio']['ci'][1]:.3f}]")
        # gate 6, printed in eval_jhu.py's exact wording so the two deliverables read alike.
        # It goes ABOVE the headline probability deliberately: if the real window is out of
        # distribution, the probability below it is not trustworthy and should not be quoted.
        print(f"  epistemic {epi_r[0]:.4g} vs held-out median {epi_med:.4g} -> {ood:.1f}x "
              f"{'⚠ OUT-OF-DISTRIBUTION' if ood > 10 else 'in-distribution'}")
        print(f"  ★ P(r_post > r_pre) = {p_gt:.3f}   against a PRIOR of {prior_p:.3f} "
              f"(shift {p_gt - prior_p:+.3f})")
        if RP.ASYMMETRIC:
            print(f"    ⚠ the priors are ASYMMETRIC, so the reference is {prior_p:.3f}, NOT 0.5. "
                  f"Quoting {p_gt:.3f} alone would overstate the evidence.")

    if wis_mode:
        W.write_json(out_json, res)
    else:
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
    print(f"\n[2p] saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
