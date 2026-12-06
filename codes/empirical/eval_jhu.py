#!/usr/bin/env python3
"""
eval_jhu.py — STAGE 2+3 of the JHU-matched model.  THIS is where the deliverable is produced.

HANDOFF §7 lists four things to read off the JHU-matched run, in order.  train_jhu.py gives the
first (a learning curve); this script gives the other three plus the real-data score:

  2. HELD-OUT COVERAGE on the replicated test grid — *the* deliverable, whichever way it goes.
     If the model returns a wide interval, that is a genuine methods result answering R3-4b ONLY
     if coverage is ~95% at each r.  Wide-but-uncalibrated is just vague and a referee will say
     so; the current r ~ 0.001 with a NARROW interval is the one indefensible outcome.
  3. VARIANCE DECOMPOSITION over the K fixed observation draws.  For each test outbreak the true
     epidemic is held fixed and only the ascertainment + delay draw varies, so the law of total
     variance splits the predictive spread exactly:
         Var(pred) = E_true[ Var_obs(pred | true) ]  +  Var_true[ E_obs(pred | true) ]
                     \___ observation noise ___/       \___ transmission noise ___/
     That answers R1-min-a (why the empirical CI is as wide as it is) with a number instead of a
     story.
  4. PRIOR CHECK.  If the likelihood is flat the "posterior" is a statement about the training
     prior — log-uniform[0.025, 20], sd(log r) = 1.930 — and not about COVID.  This script always
     prints the posterior-sd / prior-sd ratio and names the prior.  Pre-empting that is far
     stronger than being caught by it.

Stage 2 itself is the Fig-5a recipe unchanged: evidence-approximation Bayesian linear regression
as the last layer on the frozen 8-d features (predictive var = 1/beta + phi A^-1 phi', no
hand-set floor -> R3-4b), temperature-calibrated on held-out seeds, plus a near-identity affine
bias correction.

    python eval_jhu.py --ckpt models/det_tv_jhu.pt \
        --train-pt sim_out/simulation_real_jhu_train.pt \
        --test-pt  sim_out/simulation_real_jhu_test.pt \
        --A-pt sim_out/A_t_jhu.pt --k-obs 20 --real-jhu

⚠ --real-jhu scores the actual JHU record and needs impmodel, so run it from the
`0_branching_model_review/` parent (impmodel resolves `codes/real_simulation` relatively).

⚠ PROVENANCE / PRECISION (2026-07-30).  The canonical N = 6300 numbers were produced ON THE
CLUSTER at dev=cuda with bf16 autocast (Insomnia L40S, SLURM job 11816094).  A local fp32/MPS
reproduction of stage 2 (calib_diagnostic.py) reconciles with this script's JSON on 16 of 18
fields and misses two — blr.epi_median (-2.6%) and real.mu_logr (+0.0148 absolute).  Downstream
that moves the real-record median by ~1.5% (1.5501 -> 1.5732) and the ood_ratio from 1.49 to
1.66 (a ratio of two small epistemic terms, so it amplifies).  THE CLUSTER VALUES ARE CANONICAL;
do NOT re-run eval in fp32 to "fix" the difference.  `res["run"]` records device / amp mode /
observation seeds / timestamp so that provenance never again survives only in the SLURM log.
"""
import os, sys, json, time, socket, argparse
from contextlib import nullcontext
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gnn_tv_det import TVGNNDet
from splits import auto_fit_hold
import obs_layer as OL
import r_prior as RP

Z = 1.959963984540054
B_MAX, T_WIN = 21, 21
# ★ The prior comes from r_prior.py, which gen_dataset_jhu.py reads too (2026-08-06).  These two
# constants used to be HARD-CODED here while the generator took them from the environment, so a
# training set drawn on a different prior was scored against this one with no error anywhere —
# and `sd_logr`, `ci_truncated_to_prior` and the WEAKLY-INFORMATIVE grade are all computed off
# them.  calib_diagnostic.py and m_sweep.py import R_LO/R_HI from here, so they follow.
R_LO, R_HI = RP.R_LO, RP.R_HI                  # the training prior on r (log-uniform)
PRIOR_SD_LOGR = RP.PRIOR_SD_LOGR


def get_device(pref=None):
    pref = pref or os.environ.get("DEV")
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evidence_blr(Phi, y, n_iter=300):
    """Bishop 3.5 evidence approximation -> posterior (m, A^-1) + hyperparameters alpha, beta."""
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


def predict(Phi, m, Ainv, beta):
    mean = Phi @ m
    epi = np.einsum("ij,jk,ik->i", Phi, Ainv, Phi)
    return mean, 1.0 / beta + epi, epi


# ---------------------------------------------------------------------------------------------
# ★ TWO-PHASE HEAD (TWO_PHASE_PLAN §6) — a d-output BLR that KEEPS THE FULL d×d COVARIANCE.
#
# R3-3 asks for P(r_post > r_pre) and a CI on the ratio.  Both are statements about the JOINT
# posterior.  Two independent BLRs would force Cov(r_pre, r_post) = 0, which is certainly wrong —
# both are read from the SAME 8 features — and would UNDERSTATE the uncertainty on precisely the
# quantity being asked for.
#
# The conjugate matrix-normal model gives the joint for free:
#
#     Y = Φ W + E,   rows of E ~ N(0, Σ),   prior W ~ MN(0, (αI)^-1, Σ)
#     Λ = αI + ΦᵀΦ            Mn = Λ^-1 ΦᵀY
#     predict at φ*:  mean = Mnᵀφ*,   cov = (1 + φ*ᵀ Λ^-1 φ*) · Σ
#
# ⚠ NOTE THE PARAMETERISATION DIFFERS FROM `evidence_blr` ABOVE and is EXACTLY equivalent to it.
# That one carries (alpha_s, beta) with A = alpha_s·I + beta·ΦᵀΦ; here the noise scale is folded
# into Σ, so α = alpha_s·σ².  Substituting gives the same m and the same predictive variance —
# `check_two_phase_head.py` verifies this numerically to machine precision, which is the strongest
# available check that the new head has not quietly changed the shipped one-parameter answer.
def evidence_blr_multi(Phi, Y, n_iter=300, tol=1e-8):
    """Evidence-approximation BLR with d outputs and a full d×d noise covariance.

    Returns (Mn, Lam_inv, alpha, Sigma).  `Y` may be (N,) or (N, d).
    """
    Y = np.asarray(Y, float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    n, p = Phi.shape
    d = Y.shape[1]
    PtP = Phi.T @ Phi
    PtY = Phi.T @ Y
    eig = np.linalg.eigvalsh(PtP)

    alpha = 1e-2
    Sigma = np.cov(Y.T).reshape(d, d) if d > 1 else np.array([[Y.var()]])
    for _ in range(n_iter):
        Lam = alpha * np.eye(p) + PtP
        Lam_inv = np.linalg.inv(Lam)
        Mn = Lam_inv @ PtY
        gamma = float(np.sum(eig / (alpha + eig)))          # effective d.o.f.
        resid = Y - Phi @ Mn
        Sigma_new = (resid.T @ resid) / max(n - gamma, 1.0)
        # generalises alpha = gamma / (mᵀm): the scalar case is d = 1 with Sigma = sigma²
        quad = float(np.trace(Mn.T @ np.linalg.solve(Sigma_new, Mn.T).T)) if d > 1 else \
            float(Mn.T @ Mn / Sigma_new[0, 0])
        alpha_new = gamma * d / max(quad, 1e-12)
        if abs(alpha_new - alpha) < tol * alpha and np.allclose(Sigma, Sigma_new, rtol=tol):
            alpha, Sigma = alpha_new, Sigma_new
            break
        alpha, Sigma = alpha_new, Sigma_new
    Lam = alpha * np.eye(p) + PtP
    return Mn, np.linalg.inv(Lam), alpha, Sigma


def predict_multi(Phi, Mn, Lam_inv, Sigma, T_cal=None):
    """Predictive mean (n, d), covariance (n, d, d) and the epistemic scalar φᵀΛ⁻¹φ (n,).

    `T_cal` is the temperature: a scalar, or a length-d vector applied as D Σ D with
    D = diag(T_cal).  A vector calibrates each margin WITHOUT destroying the correlation, which is
    why it is the escalation path in §6 — calibrating the margins separately and reassembling does
    not yield a valid covariance.
    """
    mean = Phi @ Mn
    epi = np.einsum("ij,jk,ik->i", Phi, Lam_inv, Phi)
    S = np.asarray(Sigma, float)
    if T_cal is not None:
        D = np.diag(np.broadcast_to(np.asarray(T_cal, float), (S.shape[0],)))
        S = D @ S @ D
    cov = (1.0 + epi)[:, None, None] * S[None, :, :]
    return mean, cov, epi


def contrast(mean, cov, c=(-1.0, 1.0)):
    """Posterior of cᵀy — for c = (−1, +1) that is log(r_post / r_pre).

    Returns (mu, sd).  P(r_post > r_pre) = Phi(mu/sd); the ratio CI is exp(mu ± 1.96 sd).
    Everything R3-3 asks for is this one contrast, which is the entire reason the head keeps the
    off-diagonal term.
    """
    c = np.asarray(c, float)
    mu = mean @ c
    var = np.einsum("i,nij,j->n", c, cov, c)
    return mu, np.sqrt(var)


def prob_greater(mean, cov):
    """P(y1 > y0) elementwise, from the joint — i.e. P(r_post > r_pre)."""
    from math import erf, sqrt
    mu, sd = contrast(mean, cov)
    return np.array([0.5 * (1.0 + erf(m / (s * sqrt(2.0)))) if s > 0 else float(m > 0)
                     for m, s in zip(mu, sd)])


@torch.no_grad()
def feats(model, X, alpha, idx, A, dev, observe, amp_ctx, seed, chunk=32):
    """8-d features for outbreaks `idx` under ONE seeded observation draw."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(0, len(idx), chunk):
        b = idx[i:i + chunk]
        xo = observe(X[b].to(dev), alpha[b].to(dev), generator=g)
        with amp_ctx():
            F = model.features([xo[k] for k in range(len(b))], A)
        out.append(F.float().cpu().numpy())
    return np.concatenate(out, 0)


def load_set(path, cfg, need_alpha=True):
    ds = torch.load(path, weights_only=False, map_location="cpu")
    X = torch.stack([d.x for d in ds])
    # ⚠ This used to be `float(d.y.view(-1)[0])`, which silently DISCARDED r_post on a two-phase
    # set — the model would have been scored against r_pre twice with no error anywhere. Return
    # the full label: (n,) for the single-r design, (n, 2) for two-phase, so the shape itself
    # tells the caller which it is.
    y = np.stack([d.y.view(-1).numpy().astype(float) for d in ds])
    if y.shape[1] == 1:
        y = y[:, 0]
    if need_alpha and not hasattr(ds[0], "alpha"):
        raise ValueError(f"{path} carries no per-outbreak alpha; rebuild with build_pt.py jhu")
    a = torch.cat([d.alpha for d in ds]).float() if hasattr(ds[0], "alpha") else None
    # replay whatever ascertainment parametrisation the encoder was TRAINED under — evaluating a
    # fixed-alpha model against log-U(0.05,0.20) test observations would be a train/test mismatch
    # of exactly the kind this whole model exists to remove.
    if a is not None:
        a = OL.override_alpha(a, fixed=cfg.get("alpha_fixed"), rng_range=cfg.get("alpha_range"))
    return X, y, a


def out_stem(ckpt, override=None):
    """Basename (no extension) for this run's JSON and figure.

    ⚠ THIS FUNCTION EXISTS BECAUSE THE OUTPUT USED TO BE A FIXED `eval_jhu.json`.  Every arm
    therefore overwrote the previous one, and all three narrow-prior evaluations destroyed each
    other in turn — the file left on disk was the M = 200 wide-prior run of 2026-07-30, six weeks
    after the arms that were supposed to have replaced it.  The SLURM logs were the only surviving
    record (HANDOFF §2l-2 / NEXT_AGENT §3).

    The checkpoint stem is unique per arm by construction — `det_tv_jhu.pt`, `det_tv_jhu_m300.pt`,
    `det_tv_jhu_m300_r2.pt`, `det_tv_jhu_m400_r2.pt` — where `m<N>` is the importation count and
    `_r2` the narrow log-U[0.025, 2] prior, i.e. exactly the two axes a result must be quoted with.
    So derive the name from it and the arms can no longer collide.

    `--out-name` overrides, for the case where two runs share a checkpoint but differ in something
    the name does not capture (a different --k-obs, say).
    """
    if override:
        return override
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    for pre in ("det_tv_", "det_"):                  # strip the architecture prefix, keep the arm
        if stem.startswith(pre):
            stem = stem[len(pre):]
            break
    return f"eval_{stem}"


def main():
    ap = argparse.ArgumentParser("Post-hoc Laplace + coverage + variance split for the JHU model")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-pt", required=True, help="the set the encoder was trained on")
    ap.add_argument("--test-pt", default=None, help="replicated r grid — required for coverage")
    ap.add_argument("--A-pt", required=True)
    ap.add_argument("--k-obs", type=int, default=20,
                    help="observation draws per test outbreak (the variance split needs K>=2)")
    ap.add_argument("--real-jhu", action="store_true", help="also score the real JHU record")
    ap.add_argument("--real-alpha", type=float, default=None,
                    help="ascertainment to normalise the real input by; default = whatever the "
                         "encoder was trained under (fixed value, or the log-centre of the range)")
    ap.add_argument("--allow-prior-mismatch", action="store_true",
                    help="score against a prior the checkpoint was NOT trained on. Off by "
                         "default: the mismatch is silent otherwise and corrupts sd_logr, "
                         "ci_truncated_to_prior and the informativeness grade.")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--out-name", default=None,
                    help="basename for the JSON and figure; default is derived from --ckpt so "
                         "that two arms cannot overwrite each other (see out_stem)")
    ap.add_argument("--fig", default=None,
                    help="write a summary figure here (default out-dir/<out-name>.png)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    dev = get_device(args.device)
    use_amp = dev.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else nullcontext
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("input_transform") != "obs_log1p":
        raise ValueError("this checkpoint was not trained through the observation layer "
                         f"(input_transform={cfg.get('input_transform')!r}); use infer_real_tv.py")
    # ⚠ This script is the SINGLE-r deliverable and stays that way. A 2-output checkpoint would
    # otherwise load, run, and silently report the r_pre column as if it were `r`.
    if int(cfg.get("out_dim", 1)) != 1:
        raise SystemExit(
            f"[jhu] ✖ this checkpoint has out_dim={cfg['out_dim']} (a two-phase model). "
            f"Use eval_two_phase.py, which keeps the full 2x2 predictive covariance and reports "
            f"P(r_post > r_pre) and the ratio CI. See TWO_PHASE_PLAN §6.")
    model = TVGNNDet(h1=cfg["h1"], h2=cfg["h2"], h3=cfg["h3"], dropout=cfg["dropout"],
                     agg=cfg["agg"], gcn_normalize=cfg["gcn_normalize"],
                     add_self_loops=cfg["add_self_loops"], post_norm=cfg["post_norm"],
                     time_split=cfg.get("time_split") or (), feat_dim=int(cfg.get("feat_dim", 8)),
                     out_dim=int(cfg.get("out_dim", 1))).to(dev)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    A = torch.load(args.A_pt, map_location="cpu").to(dev)
    T, N, _ = A.shape
    TT = cfg["TT"]
    observe = OL.torch_layer(B=B_MAX, T=T_WIN, TT=TT)
    a_eff = args.real_alpha if args.real_alpha is not None else OL.effective_alpha(
        cfg.get("alpha_fixed"), cfg.get("alpha_range"))
    a_desc = ("stored log-U(0.05,0.20)" if not (cfg.get("alpha_fixed") or cfg.get("alpha_range"))
              else f"fixed {cfg['alpha_fixed']}" if cfg.get("alpha_fixed")
              else f"log-U{tuple(cfg['alpha_range'])}")
    print(f"[jhu] ckpt ep={ckpt.get('epoch')} valMSE={ckpt.get('best_val_mse'):.4f} "
          f"n_train={cfg.get('n_train')} | alpha: {a_desc} (real scored at {a_eff:.4f}) "
          f"| A=({T},{N},{N}) dev={dev}", flush=True)
    # Print the prior HERE, not only in the §7.4 block at the end: a run that dies in stage 2
    # otherwise leaves no record of which prior it was scoring against, and that is the
    # denominator of every headline number below.
    print(f"[jhu] prior: {RP.describe()}", flush=True)
    # ★ AND CHECK IT AGAINST THE CHECKPOINT (2026-08-06).  train_jhu.py records the prior it
    # trained under.  Re-running this script in a shell that has not exported R_LO/R_HI would
    # otherwise fall back to the shipped [0.025, 20] and score a narrow-prior model against a
    # prior it never saw — no error, just a wrong sd_logr, ci_truncated_to_prior and grade.
    # Checkpoints predating this block (M = 200, M = 300) carry no r_prior and are skipped, which
    # is correct: they were trained at the default the environment gives anyway.
    ck_prior = cfg.get("r_prior")
    if ck_prior:
        if (abs(ck_prior["r_lo"] - R_LO) > 1e-9 or abs(ck_prior["r_hi"] - R_HI) > 1e-9):
            msg = (f"PRIOR MISMATCH: checkpoint was trained on log-uniform"
                   f"[{ck_prior['r_lo']:g}, {ck_prior['r_hi']:g}] but this shell resolves "
                   f"[{R_LO:g}, {R_HI:g}]. Export R_LO={ck_prior['r_lo']:g} "
                   f"R_HI={ck_prior['r_hi']:g} and re-run "
                   f"(calib_diagnostic.py and m_sweep.py read the same variables, so they need it "
                   f"too). Pass --allow-prior-mismatch only if you mean to score against a "
                   f"different prior and will say so in the caption.")
            if not args.allow_prior_mismatch:
                raise SystemExit("[jhu] ✖ " + msg)
            print("[jhu] ⚠ " + msg, flush=True)
        else:
            print(f"[jhu] prior matches the checkpoint ✓ (trained labels spanned "
                  f"{ck_prior['observed'][0]:.4g}–{ck_prior['observed'][1]:.4g})", flush=True)
    else:
        print("[jhu] checkpoint records no prior (pre-2026-08-06 build) — trusting the "
              "environment; verify it is the shipped [0.025, 20] if this is det_tv_jhu*.pt",
              flush=True)

    # ---------------- Stage 2: last-layer Laplace on frozen features ----------------
    Xtr, ytr, atr = load_set(args.train_pt, cfg)
    fit, hold = auto_fit_hold(ytr, tag="jhu")          # identical folds to train_jhu.py
    Ff = feats(model, Xtr, atr, fit, A, dev, observe, amp_ctx, seed=10001)
    Fh = feats(model, Xtr, atr, hold, A, dev, observe, amp_ctx, seed=10002)
    mu_f, sd_f = Ff.mean(0), Ff.std(0) + 1e-8
    std = lambda F: np.hstack([(F - mu_f) / sd_f, np.ones((len(F), 1))])
    m, Ainv, a_hyp, beta = evidence_blr(std(Ff), ytr[fit])

    yh = ytr[hold]
    muh, vh, epih = predict(std(Fh), m, Ainv, beta)
    T_raw = float(np.quantile(np.abs(yh - muh) / np.sqrt(vh), 0.95) / Z)
    b_aff, a_aff = np.polyfit(muh, yh, 1)
    rmse = float(np.sqrt(np.mean((muh - yh) ** 2)))
    r2 = float(1 - np.sum((muh - yh) ** 2) / np.sum((yh - yh.mean()) ** 2))
    epi_med = float(np.median(epih))

    # ⚠ GUARD.  The affine correction assumes the encoder is at least directionally right.  §5l
    # predicts r may be hard to recover here, and on an uninformative encoder np.polyfit fits
    # noise and can return a NEGATIVE slope — which would silently FLIP every prediction and
    # dress the result up as calibration.  (Seen for real on the 32-outbreak smoke run: b=-0.80.)
    # When the fit is degenerate, fall back to the identity and report the raw predictions.
    affine_ok = bool(b_aff > 0.05 and r2 > 0.0)
    if not affine_ok:
        print(f"[jhu] ⚠ affine recalibration DISABLED (slope b={b_aff:.3f}, held-out R2={r2:.3f}): "
              f"the encoder carries no usable signal, so a fitted slope would only flip noise. "
              f"Reporting RAW predictions.", flush=True)
        a_aff, b_aff = 0.0, 1.0
    T_cal = float(np.quantile(np.abs(yh - (a_aff + b_aff * muh)) / (abs(b_aff) * np.sqrt(vh)), 0.95) / Z)
    print(f"[jhu] held-out: RMSE(log r)={rmse:.3f}  R2={r2:.3f} | noise 1/sqrt(beta)="
          f"{1/np.sqrt(beta):.3f} | T_raw={T_raw:.2f} affine(a={a_aff:.3f},b={b_aff:.3f}"
          f"{'' if affine_ok else ', DISABLED'})", flush=True)

    # ⚠ RUN PROVENANCE IN THE JSON, NOT ONLY IN THE JOB LOG (author's decision 3, 2026-07-30).
    # Until this block existed, `dev=cuda amp=True` and the observation seeds lived solely in
    # logs/jhu_rebuild/jhu_11816094.out, so every doc quoting this file had to cite the SLURM log
    # alongside it to say which precision produced the number — and a local fp32 rerun overwrote
    # the JSON with no record that the arithmetic had changed.  The seeds are hard-coded below
    # (there is no --seed here on purpose: the folds and the draws must be replayable from the
    # checkpoint alone), so they are recorded rather than parameterised.
    run_meta = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "device": dev, "amp": "bf16" if use_amp else "fp32",
                "torch": torch.__version__, "host": socket.gethostname(),
                "obs_seeds": {"blr_fit": 10001, "blr_hold": 10002, "test_grid_base": 20000},
                "k_obs": int(args.k_obs), "argv": sys.argv[1:]}

    res = {"ckpt": os.path.abspath(args.ckpt), "ckpt_epoch": ckpt.get("epoch"),
           "n_train": cfg.get("n_train"), "val_mse": ckpt.get("best_val_mse"),
           "run": run_meta,
           "blr": {"alpha": float(a_hyp), "beta": float(beta), "T_raw": T_raw, "T_cal": T_cal,
                   "a": float(a_aff), "b": float(b_aff), "affine_ok": affine_ok,
                   "epi_median": epi_med},
           "heldout": {"rmse_logr": rmse, "r2": r2},
           "prior": {"r_lo": R_LO, "r_hi": R_HI, "sd_logr": float(PRIOR_SD_LOGR),
                     "r_test": list(RP.R_TEST), "is_legacy": bool(RP.IS_LEGACY)},
           "alpha": {"mode": a_desc, "fixed": cfg.get("alpha_fixed"),
                     "range": cfg.get("alpha_range"), "real_scored_at": a_eff}}

    # ---------------- §7.2 + §7.3: coverage and the variance split ----------------
    cov_rows, fig_data = [], None
    if args.test_pt:
        Xte, yte, ate = load_set(args.test_pt, cfg)
        K = max(2, args.k_obs)
        print(f"[jhu] test grid: {len(Xte)} outbreaks x {K} observation draws", flush=True)
        # (K, n) predictions: draw k holds the epidemic fixed and varies only the observation
        MU = np.zeros((K, len(Xte))); VAR = np.zeros((K, len(Xte)))
        allidx = np.arange(len(Xte))
        for k in range(K):
            Fk = feats(model, Xte, ate, allidx, A, dev, observe, amp_ctx, seed=20000 + k)
            mk, vk, _ = predict(std(Fk), m, Ainv, beta)
            MU[k], VAR[k] = mk, vk

        mu_c = a_aff + b_aff * MU                       # affine-corrected mean
        sd_c = T_cal * abs(b_aff) * np.sqrt(VAR)        # temperature-calibrated sd
        lo, hi = mu_c - Z * sd_c, mu_c + Z * sd_c
        inside = (yte[None, :] >= lo) & (yte[None, :] <= hi)

        for r in np.unique(np.round(np.exp(yte), 6)):
            sel = np.isclose(np.exp(yte), r, rtol=1e-6)
            cov_rows.append({
                "r": float(r), "n": int(sel.sum()) * K,
                "coverage": float(inside[:, sel].mean()),
                "bias_logr": float((mu_c[:, sel] - yte[None, sel]).mean()),
                "width_logr": float((2 * Z * sd_c[:, sel]).mean()),
                "pred_median_r": float(np.exp(np.median(mu_c[:, sel]))),
            })
        # law of total variance, pooled per r then averaged
        v_obs = float(np.mean([np.mean(np.var(MU[:, np.isclose(np.exp(yte), c["r"], rtol=1e-6)], axis=0))
                               for c in cov_rows]))
        v_tra = float(np.mean([np.var(np.mean(MU[:, np.isclose(np.exp(yte), c["r"], rtol=1e-6)], axis=0))
                               for c in cov_rows]))
        v_tot = v_obs + v_tra
        res["coverage"] = cov_rows
        res["coverage_overall"] = float(inside.mean())
        res["variance_split"] = {"observation": v_obs, "transmission": v_tra, "total": v_tot,
                                 "observation_frac": float(v_obs / v_tot) if v_tot > 0 else None,
                                 "K": K}
        print(f"\n=== HELD-OUT COVERAGE (95% target) — the deliverable ===")
        print(f"{'r':>8} {'n':>6} {'coverage':>9} {'bias(log r)':>12} {'width(log r)':>13} {'pred med r':>11}")
        for c in cov_rows:
            flag = ("  <-- UNDER-COVERS" if c["coverage"] < 0.90 else
                    "  <-- over-covers (interval too wide)" if c["coverage"] > 0.99 else "")
            print(f"{c['r']:>8.3f} {c['n']:>6d} {c['coverage']:>9.3f} {c['bias_logr']:>12.3f} "
                  f"{c['width_logr']:>13.3f} {c['pred_median_r']:>11.3f}{flag}")
        print(f"  overall coverage {res['coverage_overall']:.3f}")
        print(f"\n=== VARIANCE SPLIT (R1-min-a) ===")
        print(f"  observation noise   {v_obs:.4f}  ({100*v_obs/v_tot:.0f}% of the spread in the "
              f"point estimate)")
        print(f"  transmission noise  {v_tra:.4f}  ({100*v_tra/v_tot:.0f}%)")
        fig_data = (yte, mu_c, sd_c, cov_rows)

    # ---------------- §7.4: is this a posterior or the prior? ----------------
    sd_hold = float(np.mean(T_cal * abs(b_aff) * np.sqrt(vh)))
    ratio = sd_hold / PRIOR_SD_LOGR
    # ⚠ THE RATIO ALONE DOES NOT DISCRIMINATE — corrected 2026-07-29.  The 0.75 threshold was
    # calibrated on the smoke run, where a deliberately useless encoder (R2 = -0.25) landed at
    # 0.81x.  The s7000 model ALSO lands at 0.81x but with held-out R2 = 0.28, i.e. genuine
    # information.  Both hit the same ratio, so `ratio > 0.75 OR r2 < 0.1` mislabels the second
    # as "essentially the prior".  The ratio measures interval WIDTH; R2 measures whether the
    # point estimate tracks truth.  A model can be wide and still informative.  Grade on both.
    res["prior_check"] = {"mean_posterior_sd_logr": sd_hold, "ratio_to_prior": float(ratio),
                          "heldout_r2": r2}
    print(f"\n=== PRIOR CHECK ===")
    print(f"  prior: r ~ log-uniform[{R_LO}, {R_HI}]  ->  sd(log r) = {PRIOR_SD_LOGR:.3f}")
    print(f"  mean held-out posterior sd(log r) = {sd_hold:.3f}  ->  {ratio:.2f}x the prior "
          f"(variance reduction {100*(1-ratio**2):.0f}%)")
    if ratio > 0.9 and r2 < 0.1:
        verdict = ("UNINFORMATIVE — the posterior IS the prior. Any interval is a statement about "
                   f"log-uniform[{R_LO}, {R_HI}], not about COVID. Name the prior explicitly.")
    elif r2 < 0.1:
        verdict = ("UNINFORMATIVE point estimate (R2 < 0.1) even though the interval narrowed; "
                   "the narrowing is not tracking truth. Treat as no information about r.")
    elif ratio > 0.75:
        verdict = (f"WEAKLY INFORMATIVE: the point estimate carries real signal (R2 = {r2:.2f}) but "
                   f"the interval is only {100*(1-ratio):.0f}% narrower in sd than the prior. "
                   f"Report the interval AND name the prior — it is a calibrated statement that the "
                   f"observable constrains r only loosely, which is a result, not a failure.")
    else:
        verdict = f"INFORMATIVE: R2 = {r2:.2f}, interval {100*(1-ratio):.0f}% narrower than the prior."
    print(f"  -> {verdict}")
    res["prior_check"]["verdict"] = verdict

    # ---------------- real JHU record ----------------
    if args.real_jhu:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pei_comparison"))
        import impmodel as IL
        real_D = IL.load_all()
        obs_real = real_D["obs"]                              # (N, 21) JHU daily reported cases
        xr = torch.log1p(torch.from_numpy(obs_real.astype(np.float32)) / a_eff)
        with torch.no_grad(), amp_ctx():
            phi = std(model.features([xr.to(dev)], A).float().cpu().numpy())
        mu_r, var_r, epi_r = predict(phi, m, Ainv, beta)
        mu_r, var_r, epi_r = float(mu_r[0]), float(var_r[0]), float(epi_r[0])
        muc = a_aff + b_aff * mu_r
        sdc = T_cal * abs(b_aff) * np.sqrt(var_r)
        ood = epi_r / max(epi_med, 1e-12)
        # ⚠ THE RAW CI CAN LEAVE THE TRAINING PRIOR, AND THE N=6300 RUN'S DOES.  Its upper bound
        # is 31.27 against a log-uniform[0.025, 20] prior: the model never saw an outbreak with
        # r > 20, so that bound is the Gaussian tail in log r extrapolating past the support, not
        # a statement about COVID.  Both intervals are emitted because they answer different
        # questions and the docs kept mixing them: quote `ci` when reporting THE MODEL'S OWN
        # OUTPUT, and `ci_truncated_to_prior` when making A STATEMENT ABOUT r — never both in one
        # sentence without saying which is which.  Same construction as calib_diagnostic's
        # score_real(), so the two artifacts agree by sharing one definition.
        ci_lo, ci_hi = float(np.exp(muc - Z * sdc)), float(np.exp(muc + Z * sdc))
        res["real"] = {"alpha": a_eff, "alpha_mode": a_desc, "jhu_cases": float(obs_real.sum()),
                       "jhu_counties": int((obs_real.sum(1) > 0).sum()),
                       # ★ WHICH 21 DAYS THIS SCORE IS OF.  The legacy anchor reads the target two
                       # days before the Feb 23 dynamics (impmodel.WINDOW_START); at the corrected
                       # anchor the same record is 2,860 cases, not 1,558, so `median` below is not
                       # comparable across anchors.  Recorded here so a JSON can never be quoted
                       # without it.
                       "window_start": real_D["window_start"],
                       "window_offset": real_D["window_offset"],
                       "mu_logr": muc, "sd_logr": float(sdc),
                       "median": float(np.exp(muc)), "mean": float(np.exp(muc + 0.5 * sdc ** 2)),
                       "ci": [ci_lo, ci_hi],
                       "ci_truncated_to_prior": [max(ci_lo, R_LO), min(ci_hi, R_HI)],
                       "ci_upper_outside_prior": bool(ci_hi > R_HI),
                       "ci_lower_outside_prior": bool(ci_lo < R_LO),
                       "epistemic": epi_r, "ood_ratio": float(ood)}
        print(f"\n=== REAL JHU RECORD ({obs_real.sum():,.0f} cases / "
              f"{(obs_real.sum(1) > 0).sum()} counties, alpha={a_eff:.4f}) ===")
        print(f"  r median {np.exp(muc):.3f}  95% CI (raw) [{ci_lo:.3f}, {ci_hi:.3f}]")
        print(f"  95% CI truncated to the training prior r ~ log-uniform[{R_LO}, {R_HI}]: "
              f"[{max(ci_lo, R_LO):.3f}, {min(ci_hi, R_HI):.3f}]"
              + ("  <-- the RAW bound(s) leave the prior support and CANNOT be quoted as-is; "
                 "quote the truncated interval and name the prior"
                 if (ci_hi > R_HI or ci_lo < R_LO) else "  (raw interval is inside the prior)"))
        print(f"  epistemic {epi_r:.4g} vs held-out median {epi_med:.4g} -> {ood:.1f}x "
              f"{'⚠ OUT-OF-DISTRIBUTION' if ood > 10 else 'in-distribution'}")
        print(f"  (old headline, from the collapsed model: r=0.497, CI [0.23, 1.20])")

    stem = out_stem(args.ckpt, args.out_name)
    out_json = os.path.join(args.out_dir, f"{stem}.json")
    if os.path.exists(out_json):
        # Same arm re-run: legitimate, and the file it replaces is reconstructible from this run.
        # A DIFFERENT arm can no longer land here at all, which is the whole point of out_stem.
        print(f"[jhu] NOTE: overwriting an earlier run of this same arm -> {out_json}", flush=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[jhu] saved -> {out_json}", flush=True)

    if fig_data is not None:
        try:
            make_fig(fig_data, res, args.fig or os.path.join(args.out_dir, f"{stem}.png"))
        except Exception as e:                       # a plotting failure must not lose the JSON
            print(f"[jhu] figure skipped: {type(e).__name__}: {e}")


def make_fig(fig_data, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yte, mu_c, sd_c, cov = fig_data
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    rt = np.exp(yte); rp = np.exp(mu_c[0])
    ax[0].loglog(rt, rp, ".", ms=3, alpha=0.35)
    lim = [min(rt.min(), rp.min()) * 0.7, max(rt.max(), rp.max()) * 1.4]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xlabel="true r", ylabel="inferred r", xlim=lim, ylim=lim,
              title=f"inferred vs true (held-out R²={res['heldout']['r2']:.2f})")

    r = [c["r"] for c in cov]
    ax[1].semilogx(r, [c["coverage"] for c in cov], "o-")
    ax[1].axhline(0.95, color="k", ls="--", lw=1)
    ax[1].set(xlabel="r", ylabel="empirical coverage", ylim=(0, 1.05),
              title=f"95% coverage (overall {res['coverage_overall']:.2f})")

    v = res["variance_split"]
    ax[2].bar(["observation", "transmission"], [v["observation"], v["transmission"]],
              color=["#c44", "#48c"])
    ax[2].set(ylabel="variance of the point estimate (log r)",
              title=f"predictive variance split — {100*v['observation_frac']:.0f}% observation")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[jhu] figure -> {path}")


if __name__ == "__main__":
    main()
