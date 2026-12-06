#!/usr/bin/env python3
"""
train_jhu.py — STAGE 1 of the JHU-MATCHED real-data model (HANDOFF §5l / §7, the critical path).

This is the train/test-matching fix the whole real-data thread has been converging on.  The
existing p1 encoder is trained on full-footprint TRUE infections and then scored on a
0.57%-thinned, delay-filtered observation; that mismatch is what drives the r ~ 0.001 collapse
(§3).  (0.57% = mass-weighted reportability 0.0476 x the SHIPPED alpha = 0.12; the 0.38% that
used to stand here is the same quantity at Pei's alpha = 0.0948 and does not describe this model.
Canonical home: results/repr_probe.json -> mass.jhu21 and config.alpha.)
Here the encoder is trained on exactly the representation it will be scored on.

    cached, never changed :  TRUE infections over the whole run, (N, 42)
                             = 21 burn-in columns + the 21-day scored window
    redrawn EVERY EPOCH   :  O ~ Poisson(Inf @ K),  x = log1p(O / alpha)
                             with the outbreak's OWN alpha — FIXED at 0.12 in the shipped design
                             (author's decision 2026-07-29; the log-U(0.05, 0.20) prior this line
                             used to name survives only behind JHU_RANDOMISE=1)

Redrawing per epoch is the Fig-5b `train_det_binom` pattern: it is free (~6 ms/batch), it is
stochastic augmentation, and it is what teaches the encoder that the observation noise is
irreducible rather than something to fit.

WHAT THIS RUN IS FOR.  §5l's k-NN on 12 summary statistics gives LOO R2 = 0.03 for r on the
reported scale with randomised nuisances (at §5l's own S_tot 11,754 / alpha 0.0948 — that figure
has no counterpart at the shipped configuration, which has no randomised arm), which predicted r
may be unrecoverable.  That is a
lower bound from a lossy projection — the GNN reads the full 3142 x 21 field — and the earlier
"don't build it" recommendation was withdrawn.  Both outcomes are publishable, but ONLY if the
held-out coverage is verified: a wide interval means something at ~95% coverage and nothing
without it.  eval_jhu.py does that half; do not read this script's val MSE as the answer.

★ OUTCOME OF THE CANONICAL N = 6300 RUN (models/det_tv_jhu.pt, results/eval_jhu.json):
best epoch 98, n_train 5,040 (val 630 / test 630 of 6,300), best val MSE 2.9128, test MSE 2.7670;
held-out R2 0.254, overall 95% coverage 0.911.  TWO THINGS NOT TO WRITE ABOUT IT.
  (a) IT WAS CUT OFF BY THE EPOCH BUDGET, NOT BY EARLY STOPPING.  The run used the full
      --epochs 100 cap; best val was still improving at ep 73, 81, 83, 87, 90, 92 and 98, and
      ep 98 is one epoch before the last, so the --patience 20 branch below never executed
      ("early stop" appears zero times in logs/jhu_rebuild/jhu_11816094.out).  The model is
      budget-limited, not converged — do not write that patience stopped it.
  (b) MORE DATA DID NOT HELP THE HEADLINE STATISTICS.  Going from the N = 1500 pilot's 1,200
      training graphs to 5,040 moved held-out R2 0.280 -> 0.254, overall coverage 0.926 -> 0.911
      and the r = 0.025 rung 0.901 -> 0.883 (which narrows the calibrated range from r in
      [0.025, 5] to [0.05, 5]).  What improved is the posterior/prior ratio (0.812 -> 0.794) and
      the affine slope (1.292 -> 0.975, i.e. the encoder no longer under-disperses).  Any
      learning-curve extrapolation from the pilot — including "head R2 -> ~0.38" — is refuted by
      measurement.

  python train_jhu.py --data-pt sim_out/simulation_real_jhu_train.pt \
                      --A-pt    sim_out/A_t_jhu.pt --tag jhu

Learning curve (§7.1): run with --subset-frac 0.25 / 0.5 / 1.0 and compare best val MSE.  The
train fold is subsampled stratified on log r; val and test folds are held fixed across the three
so the numbers are comparable.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os, sys, json, time, copy, argparse
from contextlib import nullcontext
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # realworld_data/ -> gnn_tv_det, splits
from gnn_tv_det import TVGNNDet
from splits import auto_split
import obs_layer as OL
import r_prior as RP

# must match gen_dataset_jhu.py.  T_WIN is read from the environment for the two-phase run
# (TWO_PHASE_PLAN §4: T = 56, arrays 21 + 56 = 77 columns); it defaults to the shipped 21.
B_MAX = 21
T_WIN = int(os.environ.get("T_WIN", "21"))


def get_device(pref=None):
    pref = pref or os.environ.get("DEV")
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def strat_key(ylog):
    """1-d stratification key for a possibly 2-d label.

    `splits.auto_split` and `subsample_train` both stratify on a scalar.  With a 2-d
    (log r_pre, log r_post) label there is no single ordering, so stratify on the FIRST output —
    r_pre, the parameter the phase-1 arms are compared against — and let r_post fall where it may.
    Its own marginal is still well covered because the two are drawn independently.
    """
    y = np.asarray(ylog)
    return y[:, 0] if y.ndim > 1 else y


def subsample_train(tr, ylog, frac, seed=0):
    """Keep `frac` of the train fold, stratified on log r (same block trick as splits.py)."""
    if frac >= 1.0:
        return tr
    rng = np.random.default_rng(seed)
    ylog = strat_key(ylog)
    order = tr[np.argsort(ylog[tr], kind="stable")]
    block = max(2, int(round(1.0 / frac)))
    keep = [blk[rng.integers(len(blk))] for blk in
            (order[b:b + block] for b in range(0, len(order), block))]
    return np.sort(np.array(keep, dtype=int))


@torch.no_grad()
def eval_mse(model, X, ylog, idx, A, dev, batch, amp_ctx, observe, alpha, seed):
    """MSE(log r) with a FIXED observation draw, so val curves are comparable across epochs.

    A dedicated CPU generator keeps this draw reproducible without touching the global RNG —
    reseeding globally would restart the TRAINING observation stream every epoch and silently
    turn the per-epoch augmentation back into a single fixed draw.
    """
    if len(idx) == 0:
        return float("nan")
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    se, n = 0.0, 0
    for start in range(0, len(idx), batch):
        b = idx[start:start + batch]
        xo = observe(X[b].to(dev), alpha[b].to(dev), generator=g)
        yb = torch.as_tensor(ylog[b], dtype=torch.float32).view(len(b), -1)
        with amp_ctx():
            pred = model([xo[i] for i in range(len(b))], A).view(len(b), -1)
        se += ((pred.float().cpu() - yb) ** 2).sum().item()
        n += yb.numel()          # per-ELEMENT, so a 2-d label's MSE stays on the 1-d scale
    return se / max(1, n)


def main():
    ap = argparse.ArgumentParser("Train the JHU-matched encoder (observation applied per epoch)")
    ap.add_argument("--data-pt", required=True, help="simulation_real_jhu_train.pt (x=(N,42) TRUE infections)")
    ap.add_argument("--A-pt", required=True, help="A_t_jhu.pt (21,N,N) — the SCORED-window mobility")
    ap.add_argument("--save-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--tag", default="jhu")
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", 100)))
    ap.add_argument("--patience", type=int, default=int(os.environ.get("PATIENCE", 25)))
    ap.add_argument("--batch", type=int, default=int(os.environ.get("BATCH", 16)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", 1e-3)))
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--h1", type=int, default=64)
    ap.add_argument("--h2", type=int, default=64)
    ap.add_argument("--h3", type=int, default=32)
    # PHASE-SPLIT TIME POOLING (HANDOFF §10.30 fix 1 / §10.33d-1, implemented 2026-08-20).
    # "" = shipped single mean over all T.  "21" pools [0,21) and [21,T) separately; "21,35" adds
    # the reporting-delay-contaminated middle as its own segment.  A strict generalisation of the
    # shipped encoder (see gnn_tv_det.TVGNNDet), so it cannot be less expressive.
    ap.add_argument("--time-split", default="",
                    help="comma-separated time-pooling boundaries, e.g. '21' or '21,35'; "
                         "empty = shipped single mean over all T")
    ap.add_argument("--feat-dim", type=int, default=8,
                    help="penultimate width the post-hoc BLR head reads (8 = shipped)")
    ap.add_argument("--post-norm", choices=["batch", "layer"], default=os.environ.get("POST_NORM", "batch"))
    ap.add_argument("--agg", choices=["mean", "attn"], default="mean")
    ap.add_argument("--gcn-normalize", choices=["none", "gcn"], default="none")
    ap.add_argument("--add-self-loops", action="store_true")
    ap.add_argument("--subset-frac", type=float, default=float(os.environ.get("SUBSET_FRAC", 1.0)),
                    help="§7.1 learning curve: fraction of the TRAIN fold to use (val/test unchanged)")
    # alpha is applied by the observation layer, never baked into the cached arrays, so the
    # ascertainment prior can be changed here WITHOUT regenerating any outbreaks.
    #
    # DEFAULT alpha = 0.12 (author's decision, 2026-07-29), FIXED rather than randomised.
    # Rationale, in full in README §5a: after x = log1p(O/alpha) the mean is alpha-free and only
    # the noise term scales, as E[Inf@P]/alpha — so alpha is a pure signal-to-noise knob on the one
    # r-carrying statistic, and the shipped log-U(0.05, 0.20) spread that SNR over 4x while the
    # evidence (Pei's parafit 0.0948 vs his March posterior median 0.1285) spans only 1.35x.
    # Fixing it also makes the observation model internally consistent: the reporting DELAY is
    # already fixed at Pei's Gamma(4.270, 3.250) with no randomisation. 0.12 ~ Pei's published
    # posterior median, the better-documented of his two values.
    # TWO-ALPHA (2026-08-24). Absolute values; omit for the shipped single-alpha behaviour.
    # ONE VALUE, CHOSEN IN ADVANCE — do NOT sweep. §10.43e's rho guard applies: the invasion
    # statistics are not r-free enough to calibrate alpha against, and tuning it against them
    # pushes r around through the back door.
    ap.add_argument("--alpha-pre", type=float, default=None,
                    help="phase-1 ascertainment, ABSOLUTE (omit = same as --alpha)")
    ap.add_argument("--alpha-post", type=float, default=None,
                    help="phase-2 ascertainment, ABSOLUTE (omit = same as --alpha). §10.51a pins "
                         "this at 0.12: phase 2 puts the real count at the 43rd-57th pct there, "
                         "the 90th-99th at 0.06 and the 3rd-17th at 0.25.")
    ap.add_argument("--alpha", type=float, default=float(os.environ.get("ALPHA", 0.12)),
                    help="fixed ascertainment for every outbreak (default 0.12 = Pei's March "
                         "posterior median); overrides the draw stored by gen_dataset_jhu.py. "
                         "Pass --alpha-range to randomise instead, or --alpha 0 to use the "
                         "stored per-outbreak values.")
    ap.add_argument("--alpha-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="redraw alpha log-uniform on [LO,HI] per outbreak, e.g. 0.08 0.15 "
                         "(spans Pei's parafit 0.0948 and posterior median 0.1285 with margin)")
    ap.add_argument("--fixed-obs", action="store_true",
                    help="ablation: draw the observation ONCE instead of every epoch")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 123)))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    dev = get_device(args.device)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    use_amp = dev.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else nullcontext
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    t0 = time.time()
    print(f"[{args.tag}] loading {args.data_pt}", flush=True)
    graphs = torch.load(args.data_pt, weights_only=False, map_location="cpu")
    TT = graphs[0].x.shape[1]
    if TT != B_MAX + T_WIN:
        raise ValueError(f"x has {TT} columns, expected {B_MAX + T_WIN} (burn-in + window). "
                         f"Rebuild with build_pt.py jhu — it must NOT slice the burn-in away.")
    if not hasattr(graphs[0], "alpha"):
        raise ValueError("Data objects carry no `alpha`. gen_dataset_jhu.py randomises "
                         "ascertainment per outbreak and build_pt.py must carry it through; a "
                         "single global alpha in the loader would train the wrong model.")
    # x stays TRUE infections on the raw scale — log1p is applied by the observation layer.
    X = torch.stack([g.x for g in graphs])                                   # (n, N, 42)
    alpha = torch.cat([g.alpha for g in graphs]).float()                     # (n,)
    # (n, d): d = 1 for the shipped log-r model, 2 for (log r_pre, log r_post).  Taken from the
    # DATA, not a flag — build_pt.py writes a 2-vector only when labels.csv carried r_post, so the
    # label file is the single record of which design produced these outbreaks.
    ylog = np.stack([g.y.view(-1).numpy().astype(float) for g in graphs])
    OUT_DIM = ylog.shape[1]
    # captured before `del graphs` below
    tau_val = int(graphs[0].tau.view(-1)[0]) if hasattr(graphs[0], "tau") else None
    del graphs
    if args.alpha_range is not None:
        args.alpha = None                       # --alpha-range wins over the 0.12 default
    elif args.alpha is not None and args.alpha <= 0:
        args.alpha = None                       # --alpha 0 = keep the stored per-outbreak draw
    a_stored = (float(alpha.min()), float(alpha.max()))
    alpha = OL.override_alpha(alpha, fixed=args.alpha, rng_range=args.alpha_range)
    mode = ("fixed %g" % args.alpha if args.alpha is not None else
            "log-U%s" % (tuple(args.alpha_range),) if args.alpha_range else "stored per-outbreak")
    print(f"[{args.tag}] ascertainment: {mode}  (stored draw was log-U[{a_stored[0]:.3f}, "
          f"{a_stored[1]:.3f}]; alpha is a pure signal-to-noise knob here — README §5a)", flush=True)

    A = torch.load(args.A_pt, map_location="cpu")
    # CAST A TO bf16 BEFORE IT REACHES autocast — this is what makes the 56-day model fit.
    #
    # Job 12146538 died with `CUDA OutOfMemory: Tried to allocate 1.03 GiB` on a 47.4 GiB A6000,
    # and that number is the tell: 56 x 3142 x 3142 x 2 bytes = 1.0296 GiB is EXACTLY one bf16
    # copy of A.  The mechanism:
    #
    #   * `encode_one` makes THREE `torch.bmm(A_use, ...)` calls, and `features()` runs it once
    #     PER SAMPLE in a list comprehension -> 3 x batch = 48 bmm calls per step at --batch 16.
    #   * `bmm` is on autocast's bf16 list, so each call casts its fp32 A argument to bf16.
    #     Autocast's cast CACHE does not help: it only covers tensors that are leaves requiring
    #     grad (i.e. parameters), and A requires no grad, so every call materialises a new copy.
    #   * Each copy is SAVED FOR BACKWARD — grad w.r.t. the features needs A — so none is freed
    #     until the step ends.
    #
    # 48 x 1.03 GiB = 49.4 GiB of A copies alone, against a 47.4 GiB card; it died partway through
    # the batch with 46.78 GiB allocated.  This is also exactly why the 21-day arms were fine:
    # there A is (21,N,N), the copy is 0.39 GiB, and 48 of them is 18.6 GiB.  The window went
    # 21 -> 56 and the dominant term went with it.
    #
    # Casting ONCE here makes autocast a no-op on A: all 48 bmms then share one tensor, and the
    # peak drops from ~50 GiB to ~4.5 GiB (1.03 A + ~2.9 activations).  The maths is unchanged —
    # the bmm was already computing in bf16, so this only stops the identical rounding being
    # redone 48 times.  It also halves A's host RAM and its host->device transfer.
    #

    if use_amp and A.dtype == torch.float32:
        A = A.to(torch.bfloat16)
    A = A.to(dev)
    T, N, _ = A.shape
    if T != T_WIN:
        raise ValueError(f"A has T={T}; the JHU model scores a {T_WIN}-day window (A_t_jhu.pt)")
    # the two-alpha ramp, built once and stamped into the checkpoint below so eval cannot drift
    a_stored = OL.effective_alpha(args.alpha, args.alpha_range)
    a_ratio = OL.phase_alpha_ratio(args.alpha_pre, args.alpha_post, a_stored, T_WIN, tau_val)
    if a_ratio is not None:
        print(f"[{args.tag}] ★ TWO-ALPHA: effective pre={a_ratio[0] * a_stored:.5f} "
              f"post={a_ratio[-1] * a_stored:.5f} (stored {a_stored:.4f}, tau={tau_val}) "
              f"-> ratios {a_ratio[0]:.4f} / {a_ratio[-1]:.4f}")
    observe = OL.torch_layer(B=B_MAX, T=T_WIN, TT=TT, alpha_ratio=a_ratio)
    rp = OL.reportability(T_WIN)
    print(f"[{args.tag}] {len(X)} outbreaks | x=({N},{TT}) TRUE | A=({T},{N},{N}) | "
          f"alpha in [{alpha.min():.3f},{alpha.max():.3f}] | dev={dev} amp={use_amp} "
          f"| {time.time()-t0:.0f}s", flush=True)
    print(f"[{args.tag}] reportability of a window-day infection: day 0 {rp[0]:.2f} -> "
          f"day 7 {rp[7]:.2f} -> day 14 {rp[14]:.2f} -> day 20 {rp[20]:.2f}", flush=True)

    obs_lo, obs_hi = float(np.exp(ylog.min())), float(np.exp(ylog.max()))
    print(f"[{args.tag}] prior: {RP.describe()}", flush=True)
    names = ["r"] if OUT_DIM == 1 else ["r_pre", "r_post"]
    if OUT_DIM > 1:
        print(f"[{args.tag}] {RP.describe2()}", flush=True)
    print(f"[{args.tag}] label is {OUT_DIM}-d: {', '.join('log ' + n for n in names)}", flush=True)
    print(f"[{args.tag}] labels span r in [{obs_lo:.4g}, {obs_hi:.4g}], "
          f"Var[log r] = {np.var(ylog):.3f} (a constant predictor scores exactly this)", flush=True)
    if OUT_DIM > 1:
        # Per-parameter variance is what each output's MSE is measured against; the shared MSE

        # (1.600 vs 2.339 at [0.025,2] / [0.025,5]), so the shared MSE is no longer a like-for-like
        # average — read the per-parameter R2 from eval_two_phase.py, not this number.
        for k, nm in enumerate(names):
            print(f"[{args.tag}]   Var[log {nm}] = {np.var(ylog[:, k]):.3f}", flush=True)
        print(f"[{args.tag}] changepoint tau = {tau_val} (window day; r_pre on 0..{tau_val-1}, "
              f"r_post on {tau_val}..{T_WIN-1})" if tau_val is not None else
              f"[{args.tag}] ⚠ no `tau` carried on the Data objects — rebuild with build_pt.py",
              flush=True)
    # The .pt was generated in a different job.  If its labels do not sit inside the prior this
    # shell resolves, one of the two is wrong and every downstream ratio is scored against the
    # wrong denominator — refuse rather than train for 1.5 h and produce a mislabelled number.
    #

    # which is wrong the moment r_post carries its own wider prior: legitimate r_post draws above
    # R_HI would abort the run.  Each output is checked against ITS OWN prior, which also catches
    # the sharper error — a set generated symmetric being trained as asymmetric, or vice versa.
    bounds = [(RP.R_LO, RP.R_HI)] + ([(RP.R_LO2, RP.R_HI2)] if OUT_DIM > 1 else [])
    for k, (p_lo, p_hi) in enumerate(bounds):
        k_lo, k_hi = float(np.exp(ylog[:, k].min())), float(np.exp(ylog[:, k].max()))
        if k_lo < p_lo * (1 - 1e-6) or k_hi > p_hi * (1 + 1e-6):
            raise ValueError(
                f"{names[k]} labels span [{k_lo:.4g}, {k_hi:.4g}], outside its resolved prior "
                f"[{p_lo:g}, {p_hi:g}]. Either this .pt was generated at a different prior, or "
                f"R_LO/R_HI"
                + ("/R_LO2/R_HI2 are" if OUT_DIM > 1 else " are")
                + " not exported into this job. Fix the environment; do not train.")


        # The loop above fires when the labels fall OUTSIDE the resolved prior, i.e. when the
        # training prior is too NARROW.  The opposite mismatch raises nothing: a set generated at
        # R_HI2 = 4 and trained in a shell that never exported it falls back to the default 5, the
        # labels sit comfortably inside, and the checkpoint records the WRONG prior — which
        # eval_two_phase.py then uses for `ci_truncated_to_prior` AND for the prior
        # P(r_post > r_pre) reference (0.586 instead of 0.568).  Nothing in the run would say so.
        # `run_two_phase.sh`'s own GEN_ONLY message used to print only HALF_LIFE/OUT_ROOT/TAG/
        # SBATCH_EXTRA for the TRAIN_ONLY follow-up, so following it verbatim produced exactly this.
        # With n log-uniform draws the observed max sits within (ln hi/lo)/n of the top — 0.08% at
        # n = 6,300 — so an observed max well below the prior top can only mean the priors disagree.
        if len(ylog) >= 1000:
            for k, (p_lo, p_hi) in enumerate(bounds):
                k_lo, k_hi = float(np.exp(ylog[:, k].min())), float(np.exp(ylog[:, k].max()))
                if k_hi < p_hi * 0.9 or k_lo > p_lo * 1.1:
                    raise ValueError(
                        f"{names[k]} labels span [{k_lo:.4g}, {k_hi:.4g}] but the resolved prior is "
                        f"[{p_lo:g}, {p_hi:g}] — the data covers only "
                        f"{100 * (np.log(k_hi / k_lo) / np.log(p_hi / p_lo)):.0f}% of it. At "
                        f"n = {len(ylog)} that cannot happen by chance, so this .pt was generated "
                        f"at a DIFFERENT prior than this job resolved. Export the SAME "
                        f"R_LO/R_HI/R_LO2/R_HI2 used for generation; do not train — the checkpoint "
                        f"would record the wrong prior and eval would truncate and score "
                        f"P(r_post > r_pre) against the wrong reference.")

    tr_all, va, te = auto_split(strat_key(ylog), tag=args.tag)
    tr = subsample_train(tr_all, ylog, args.subset_frac, args.seed)
    if args.subset_frac < 1.0:
        print(f"[{args.tag}] learning-curve run: train fold {len(tr_all)} -> {len(tr)} "
              f"(frac {args.subset_frac}); val/test held fixed", flush=True)

    time_split = tuple(int(x) for x in args.time_split.replace(" ", "").split(",") if x) \
        if args.time_split else ()
    if time_split:
        print(f"[{args.tag}] ★ phase-split time pooling at {time_split} "
              f"(tau from data = {tau_val}); feat_dim={args.feat_dim}", flush=True)
        if tau_val is not None and tau_val not in time_split:
            print(f"[{args.tag}] ⚠ tau={tau_val} is NOT among the split boundaries {time_split} — "
                  f"intentional only if you are testing a delay-shifted split.", flush=True)
    model = TVGNNDet(h1=args.h1, h2=args.h2, h3=args.h3, dropout=args.dropout,
                     agg=args.agg, gcn_normalize=args.gcn_normalize,
                     add_self_loops=args.add_self_loops, post_norm=args.post_norm,
                     out_dim=OUT_DIM, time_split=time_split, feat_dim=args.feat_dim).to(dev)
    model.set_A(A)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    crit = torch.nn.MSELoss()

    cfg = {"h1": args.h1, "h2": args.h2, "h3": args.h3, "dropout": args.dropout,
           "agg": args.agg, "gcn_normalize": args.gcn_normalize,
           "add_self_loops": bool(args.add_self_loops), "post_norm": args.post_norm,
           # log1p is False because obs_layer already returns log1p(O/alpha); anything loading
           # this checkpoint must go through the observation layer, not feed raw counts.
           "log1p": False, "input_transform": "obs_log1p", "B_MAX": B_MAX,
           "T": int(T), "TT": int(TT), "N": int(N),
           # eval_jhu.py rebuilds the encoder from this dict, so out_dim MUST travel with it.
           # Checkpoints written before 2026-08-13 have no such key and default to 1.

           # rebuild site must read them from here or load_state_dict fails with a shape error.
           "out_dim": int(OUT_DIM), "tau": tau_val,
           "time_split": list(time_split), "feat_dim": int(args.feat_dim),
           "n_train": int(len(tr)), "subset_frac": float(args.subset_frac),
           "fixed_obs": bool(args.fixed_obs),
           # eval_jhu.py replays these so the Laplace fit, the test grid and the real-data
           # normalisation all see the same ascertainment the encoder was trained under.
           # the two-alpha parametrisation TRAVELS WITH THE CHECKPOINT (2026-08-24), so
           # eval_two_phase.py rebuilds the identical per-day alpha instead of being told it on a
           # command line that can be forgotten. None/None reads back as the single-alpha no-op.
           "alpha_pre": args.alpha_pre, "alpha_post": args.alpha_post,
           # 2026-09-10 (PLAN §5h-11): which day the two-alpha ramp is indexed by.  Stamped so
           # eval_two_phase.py can rebuild the SAME observation model; a checkpoint without this
           # key predates the change and was trained on "report".
           # MUST equal obs_layer.torch_layer's default.  Until 2026-09-11 this said "infection"
           # while obs_layer trained with "report": a job without JHU_ALPHA_INDEX in its environment
           # would have trained report-day and STAMPED infection-day, and eval_two_phase (which
           # follows the stamp) would then rebuild a DIFFERENT observation model than was trained.
           "alpha_index": os.environ.get("JHU_ALPHA_INDEX", "report"),
           "alpha_fixed": args.alpha,
           "alpha_range": list(args.alpha_range) if args.alpha_range else None,
           # THE PRIOR TRAVELS WITH THE CHECKPOINT (2026-08-06).  eval_jhu.py resolves the prior
           # from the environment, so re-running it later in a shell without R_LO/R_HI would score
           # a narrow-prior model against the shipped [0.025, 20] — silently producing a wrong
           # sd_logr, a wrong ci_truncated_to_prior and a wrong informativeness grade.  Recording
           # it here lets eval_jhu.py REFUSE that instead of guessing.  `observed` is measured off
           # the labels, so it also catches a .pt built at a different prior than the env claims.
           "r_prior": {"r_lo": RP.R_LO, "r_hi": RP.R_HI, "r_test": list(RP.R_TEST),
                       "sd_logr": float(RP.PRIOR_SD_LOGR),
                       "observed": [float(np.exp(ylog.min())), float(np.exp(ylog.max()))]},
           # r_post's own prior, when the two differ.  `prior_p_greater` is the reference the
           # posterior P(r_post > r_pre) must be quoted against — it is 0.5 ONLY when the two
           # priors coincide, and reporting a posterior without it is meaningless.
           "r_prior2": ({"r_lo": RP.R_LO2, "r_hi": RP.R_HI2, "r_test": list(RP.R_TEST2),
                         "sd_logr": float(RP.PRIOR_SD_LOGR2),
                         "asymmetric": bool(RP.ASYMMETRIC),
                         "prior_p_post_gt_pre": float(RP.prior_p_greater()),
                         "observed": [float(np.exp(ylog[:, 1].min())),
                                      float(np.exp(ylog[:, 1].max()))]}
                        if OUT_DIM > 1 else None)}
    out = os.path.join(args.save_dir, f"det_tv_{args.tag}.pt")
    hist_path = os.path.join(args.save_dir, f"history_{args.tag}.json")

    if args.fixed_obs:      # ablation: one draw for the whole run, to price the augmentation
        torch.manual_seed(args.seed + 991)
        X_fixed = torch.cat([observe(X[i:i + 64], alpha[i:i + 64]).cpu()
                             for i in range(0, len(X), 64)])

    best_vm, best_state, best_ep, history = float("inf"), None, -1, []
    for ep in range(args.epochs):
        model.train()
        order = np.random.permutation(tr)
        tot = nb = 0
        for start in range(0, len(order), args.batch):
            b = order[start:start + args.batch]
            if len(b) < 2:                      # BatchNorm needs >=2 in train mode
                continue
            if args.fixed_obs:
                xo = X_fixed[b].to(dev)
            else:
                xo = observe(X[b].to(dev), alpha[b].to(dev))   # FRESH draw, every epoch
            # (batch, d) for both — `.view(-1)` would have silently flattened a 2-d label into a
            # 1-d one and trained on interleaved (r_pre, r_post) pairs.
            y = torch.as_tensor(ylog[b], dtype=torch.float32, device=dev).view(len(b), OUT_DIM)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                pred = model([xo[i] for i in range(len(b))], A).view(len(b), OUT_DIM)
                loss = crit(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()); nb += 1

        vm = eval_mse(model, X, ylog, va, A, dev, args.batch, amp_ctx, observe, alpha, seed=4242)
        sch.step(vm)
        history.append({"epoch": ep, "train_mse": tot / max(1, nb), "val_mse": vm,
                        "n_train": int(len(tr))})
        if vm < best_vm:
            best_vm, best_state, best_ep = vm, copy.deepcopy(model.state_dict()), ep
            torch.save({"model_state": best_state, "config": cfg, "tag": args.tag,
                        "epoch": best_ep, "best_val_mse": best_vm, "test_mse": None}, out)
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"[{args.tag}] ep {ep:3d} loss {tot/max(1,nb):.3f} valMSE {vm:.3f} "
                  f"best {best_vm:.3f}@{best_ep} lr {opt.param_groups[0]['lr']:.1e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if ep - best_ep >= args.patience:
            print(f"[{args.tag}] early stop at ep {ep}", flush=True)
            break

    model.load_state_dict(best_state)
    test_mse = eval_mse(model, X, ylog, te, A, dev, args.batch, amp_ctx, observe, alpha, seed=777)
    torch.save({"model_state": best_state, "config": cfg, "tag": args.tag,
                "epoch": best_ep, "best_val_mse": best_vm, "test_mse": test_mse}, out)
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    var_y = float(np.var(ylog[te])) if len(te) else float("nan")
    print(f"[{args.tag}] BEST val {best_vm:.4f} @ ep {best_ep} | test MSE {test_mse:.4f} "
          f"(Var[log r] on test = {var_y:.3f} -> R2 = {1 - test_mse/var_y:.3f}) -> {out}")
    print(f"[{args.tag}] ⚠ R2 here is NOT the deliverable — run eval_jhu.py for the held-out "
          f"per-r COVERAGE, which is what decides whether a wide interval means anything.")
    print(f"[{args.tag}] total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
