"""
JHU observation layer, for ON-THE-FLY application during training (the Fig-5b pattern).

Fig-5b caches TRUE infections and re-draws the observation every epoch:

    o = torch.binomial(x_true, rho); x = log1p(o / 0.15)

That is the right pattern and this keeps it, but the JHU observation model is not a per-cell
thinning — it adds a reporting DELAY, which is a convolution in time:

    ascertain :  k_{l,s} ~ Binomial( Inf_{l,s}, alpha )   alpha = 0.12 in the shipped model
                                                          (0.0948 = Pei's fit, the legacy default
                                                           of this module — see ALPHA below)
    delay     :  each ascertained case is reported on day  s + ceil(Gamma(4.27, 3.25))
    keep      :  reports landing inside the scored window [B, B+T-1]

Four consequences, all of which the caller must respect:

 1. CACHE THE FULL RUN, INCLUDING BURN-IN.  Reports landing in the window come from infections
    at ANY earlier time.  Section 5h found 74 of JHU's 249 reporting counties are exactly this
    class — infected before 21 Feb, reported inside the window.  Caching only the scored window
    silently deletes them.

 2. ONLY ~4.7% OF IN-WINDOW INFECTIONS ARE EVER REPORTABLE — AND THAT IS ONE OF THREE DIFFERENT
    NUMBERS, ALL OF WHICH HAVE BEEN CALLED "the reportability".  Keep them apart:

      (a) PER-DAY reportability curve, alpha-free.  P(an infection on window-day t is reported
          before the 21-day window closes) = 0.83 (t=0) -> 0.51 (t=7) -> 0.09 (t=14) -> 0.00
          (t=20).  Its UNWEIGHTED mean over the 21 days is 0.353 — that mean is NOT "the
          reportability" and must never be quoted as one.  (`reportability()` below.)
      (b) MASS-WEIGHTED by the epidemic curve, still alpha-free = 0.047.  Measured against the
          simulator's own output: analytic 0.0465, realised 0.0476 (idealised-exponential
          control 0.0509).  The 7.5x drop from (a) to (b) is entirely the epidemic profile —
          87.3% of window infection mass falls on days 14-20, and those infections have
          essentially no chance of being reported before the window shuts.
      (c) x alpha = the fraction that surfaces as a reported case = 0.57% at the SHIPPED
          alpha = 0.12 (99.4% never reported).  At Pei's parafit alpha = 0.0948 the same
          calculation gives 0.44% / 99.6% — the "0.38% / 99.6%" pair that circulated in the docs
          belongs to that alpha, not to the shipped model.  Always quote the alpha with (c).

    Canonical home for (b) and (c): results/repr_probe.json -> mass.jhu21 (analytic / empirical /
    idealised) and config.alpha.  This is why the encoder must be trained on this representation
    rather than on true infections.

 3. IMPLEMENTATION.  Splitting each cell's ascertained cases across future days is multinomial,
    but the marginal for each destination day is Binomial(Inf, alpha * p_d), and the induced
    negative correlation between destination days is negligible here because
    alpha * p_d <= 0.0079 AT THE SHIPPED alpha = 0.12 (max p_d = 0.0661 at d = 11 days; the bound
    is 0.0063 at Pei's alpha = 0.0948 and 0.0132 at the top of the retired log-U(0.05, 0.20)
    prior).  The bound below and the one in torch_layer's docstring are the SAME inequality at
    two different alphas — state the alpha or the file reads as if it contradicts itself.
    So the whole layer is a small stack of binomial draws against a precomputed delay kernel —
    vectorised, GPU-friendly, and cheap enough to redraw every epoch.

 4. THE DELAY THIS FILE APPLIES HAS MEAN 14.38 d, NOT 13.88 d.  shape * scale = 13.8775 d is the
    mean of the CONTINUOUS Gamma(4.270, 3.250) — the right number to quote when citing Pei's
    fitted parameters.  The code samples ceil(Gamma) in whole days, so E[ceil(X)] = 14.3766 d
    over the KMAX = 60 support (14.3775 d untruncated).  sd is 6.72 d under both conventions —
    the ceiling shifts the mean by +0.5 d and leaves the sd unchanged.  Quote 14.38 d for the
    APPLIED delay and 13.88 d only for Pei's parameters; the gap is the ceiling, not a discrepancy.
    (`__main__` below prints 14.38 — that print and this note are now consistent.)

Verified against pei_comparison/impmodel.observe() in __main__ below.
"""
import os

import numpy as np

# ⚠ LEGACY DEFAULT, NOT THE OPERATING VALUE.  ALPHA = 0.0948 is Pei's parafit ascertainment and
# is kept only as the fallback for the __main__ cross-check and for `effective_alpha`'s `default`.
# EVERY LIVE CALL SITE PASSES alpha EXPLICITLY: the shipped JHU-matched model fixes alpha = 0.12
# (gen_dataset_jhu.FIXED["alpha"]; results/eval_jhu.json -> alpha.mode = "fixed 0.12"), the
# training loader applies each sample's own per-outbreak alpha through torch_layer's `alpha_b`,
# and eval_jhu.py normalises the real record by OL.effective_alpha(cfg...).  Do not read 0.0948
# off this line and call it "the model's ascertainment".
ALPHA = 0.0948          # Pei's fitted ascertainment (parafit row 5) — see the note above
# ★ ITS DATE, which the line above does not carry (added 2026-08-24, HANDOFF §10.44b):
# pei_source/README.md — "parafit.mat: model parameters estimated using data until March 13".
# Window-day 20 is 2020-03-14, so 0.0948 is Pei's PHASE-1 ascertainment, not a March value.
# His own output implies 0.106 pre-tau / 0.115 post-tau (alpha_anchor.py), i.e. the pinned
# 0.12 is within 15% on both sides and a suppressed phase 1 is NOT supported.
DSHAPE, DSCALE = 4.270, 3.250
KMAX = 60               # delay support: P(delay > 60 d) is ~0


ALPHA_POST = 0.1285     # Pei's published March posterior median (parafit fit is ALPHA = 0.0948)
ALPHA_SEED = 20260729   # so a redraw is identical in the trainer and the evaluator


def override_alpha(alpha_stored, fixed=None, rng_range=None, seed=ALPHA_SEED):
    """Replace the per-outbreak ascertainment stored by gen_dataset_jhu.py.

    ★ WHY THIS IS CHEAP.  alpha is applied by the observation LAYER, not baked into the cached
    arrays — the stored infections are alpha-free.  So the alpha prior can be changed and the
    model retrained without regenerating a single outbreak.

    ★ WHY IT MATTERS.  After the normalisation x = log1p(O/alpha) with O ~ Poisson(alpha·Inf@P):

        E[O/alpha]   = Inf@P                       <- alpha cancels exactly; no scale information
        Var[O/alpha] = E[Inf@P]/alpha + Var(Inf@P)
                       \__ Poisson noise __/        \__ the r signal (§5d burstiness) __/

    so alpha is NOT a scale nuisance at all — it is a pure signal-to-noise knob, and the SNR of
    the only r-carrying statistic is LINEAR in alpha.  The then-shipped prior log-U(0.05, 0.20)
    therefore spreads the r-signal-to-noise ratio over a 4x range across the training set, while
    the evidence for alpha spans only 0.0948 (Pei's parafit) to 0.1285 (his March posterior
    median) — a factor of 1.35.  The reporting DELAY, which does at least as much observational
    damage, is meanwhile held FIXED at Pei's Gamma(4.270, 3.250) with no randomisation at all.
    Randomising alpha 3x wider than the evidence, while fixing the delay, is not a defensible
    asymmetry — narrow it, or fix both.

    ★ OUTCOME (2026-07-29): fix both.  alpha is now pinned at 0.12 for training, the test grid and
    the real-data normalisation (results/eval_jhu.json -> alpha.mode = "fixed 0.12"); 0.0948 and
    0.1285 remain the two published evidence points and are NOT the operating value.  This
    function is therefore called with `fixed=0.12` on the live path; `rng_range` exists for the
    JHU_RANDOMISE=1 control.

    fixed      : scalar alpha for every outbreak
    rng_range  : (lo, hi) -> redraw log-uniform per outbreak, deterministic in index order
    """
    import numpy as np
    n = len(alpha_stored)
    if fixed is not None:
        import torch
        return torch.full((n,), float(fixed), dtype=torch.float32)
    if rng_range is not None:
        import torch
        lo, hi = float(rng_range[0]), float(rng_range[1])
        rng = np.random.default_rng(seed)
        return torch.tensor(np.exp(rng.uniform(np.log(lo), np.log(hi), n)), dtype=torch.float32)
    return alpha_stored


def effective_alpha(fixed=None, rng_range=None, default=ALPHA):
    """The alpha the real input should be normalised by, given how training was parametrised."""
    import numpy as np
    if fixed is not None:
        return float(fixed)
    if rng_range is not None:
        return float(np.sqrt(float(rng_range[0]) * float(rng_range[1])))   # log-prior centre
    return float(default)


def phase_alpha_ratio(alpha_pre, alpha_post, alpha_stored, T, tau):
    """The (T,) multiplier turning the STORED alpha into (alpha_pre before tau, alpha_post after).

    ★ THE CANONICAL IMPLEMENTATION (2026-08-24). `torch_layer`'s `alpha_ratio` multiplies the alpha
    each outbreak already carries, so an ABSOLUTE alpha_pre/alpha_post must be divided by the stored
    value first. Getting that wrong is not hypothetical: `invasion_real_vs_sim.py` used to build
    `alpha_pre/alpha_post` and pin phase 2 to 1.0, which silently discarded the absolute alpha_post
    and made the effective alpha_pre 0.12 x (alpha_pre/alpha_post) — see HANDOFF §10.52.

    ⛔ TRAIN AND EVAL MUST USE THE SAME VECTOR for GENERATING observations. train_jhu.py stamps
    alpha_pre/alpha_post into the checkpoint config and eval_two_phase.py rebuilds the vector from
    there, so the two cannot drift.
    ★ BUT THE REAL RECORD IS DIVIDED BY THE SCALAR, NOT BY THIS VECTOR (corrected 2026-09-07,
    branching_core PLAN §5g).  `torch_layer` divides the simulated reports by the scalar stored
    alpha, so the ramp stays visible in every training input; the real record must be divided the
    same way.  An earlier version of this docstring said the opposite and eval_two_phase.py
    followed it; measured on one checkpoint, that per-day division put the record 6.5x out of
    distribution against 2.6x for the scalar and halved r_pre.

    Either bound may be None, meaning "leave that phase at the stored alpha". Returns None if both
    are None, which is the exact no-op the shipped single-alpha runs rely on.
    """
    import numpy as np
    if alpha_pre is None and alpha_post is None:
        return None
    if not float(alpha_stored) > 0:
        raise ValueError(f"stored alpha must be positive, got {alpha_stored}")
    if tau is None:
        raise ValueError("phase_alpha_ratio needs tau; a two-alpha run is meaningless without a "
                         "phase changepoint (single-r sets carry none)")
    pre = float(alpha_stored if alpha_pre is None else alpha_pre) / float(alpha_stored)
    post = float(alpha_stored if alpha_post is None else alpha_post) / float(alpha_stored)
    v = np.full(int(T), post, dtype=np.float32)
    v[:int(tau)] = pre
    return v


def delay_kernel(kmax=KMAX, shape=DSHAPE, scale=DSCALE):
    """p[d] = P( ceil(Gamma(shape, scale)) == d ),  d = 0 .. kmax."""
    import scipy.stats as SSA
    # ceil(X) == d  <=>  d-1 < X <= d, so p[d] = cdf(d) - cdf(d-1); with cdf(-1) := 0 the
    # diff below already lands P(ceil == d) at index d — do NOT shift it again.
    edges = SSA.gamma.cdf(np.arange(0, kmax + 1), shape, scale=scale)
    p = np.diff(np.concatenate([[0.0], edges]))
    return p / p.sum()


def reportability(T, kernel=None):
    """P(an infection on window-day t is reported before the window closes)."""
    k = delay_kernel() if kernel is None else kernel
    cum = np.cumsum(k)
    return np.array([cum[min(T - 1 - t, len(k) - 1)] if t <= T - 1 else 0.0
                     for t in range(T)])


def observe_np(full, B, T, rng, alpha=ALPHA, kernel=None):
    """full = (N, B+T) TRUE infections over the WHOLE run. Returns (N, T) reported cases.

    Independent binomial per (source day, destination day) rather than an exact multinomial
    split — see note 3 in the module docstring.
    """
    k = delay_kernel() if kernel is None else kernel
    N, TT = full.shape
    out = np.zeros((N, T))
    src = np.rint(full).astype(np.int64)
    for s in range(TT):
        n = src[:, s]
        if not n.any():
            continue
        d_lo, d_hi = max(B - s, 0), min(B + T - 1 - s, len(k) - 1)
        if d_hi < d_lo:
            continue
        for d in range(d_lo, d_hi + 1):
            q = alpha * k[d]
            if q <= 0:
                continue
            out[:, s + d - B] += rng.binomial(n, q)
    return out


def obs_matrix(B, T, TT, alpha=ALPHA, kernel=None):
    """The whole observation model as ONE linear operator K, shape (TT, T).

    A case infected on run-day s is reported on window-day t = s + d - B, where d is its delay.
    So  K[s, t] = alpha * p[t + B - s],  and  E[O] = Inf @ K.

    This is what makes per-epoch redrawing cheap: ascertainment and a 14-day delay together
    are a single matmul, not a per-cell operation.
    ★ `alpha` MAY BE A LENGTH-T VECTOR (added 2026-08-23), indexed by the REPORTING day t — not by
    the infection day s.  That is the right axis for an ascertainment RAMP: a case infected on
    run-day s is ascertained according to the testing capacity that existed when it was *reported*.
    A scalar reproduces the previous behaviour exactly (see the __main__ self-test).
    """
    k = delay_kernel() if kernel is None else kernel
    a = np.asarray(alpha, dtype=float)
    if a.ndim == 0:
        a = np.full(T, float(a))
    elif a.shape != (T,):
        raise ValueError(f"alpha must be a scalar or a length-T={T} vector; got shape {a.shape}")
    K = np.zeros((TT, T))
    for s in range(TT):
        for t in range(T):
            d = t + B - s
            if 0 <= d < len(k):
                K[s, t] = a[t] * k[d]
    return K


def torch_layer(B, T, TT, alpha=ALPHA, kernel=None, exact=False, alpha_ratio=None,
                alpha_index=None):
    """Returns observe(x_true, alpha_b=None) for use inside the training loop.

    x_true : (batch, N, TT) TRUE infections over the WHOLE run, cached once and never changed.
    Redraw every epoch — that IS the augmentation, and it is what teaches the encoder that the
    observation noise is irreducible.

    alpha_b : optional (batch,) PER-OUTBREAK ascertainment.  gen_dataset_jhu.py stores each
    outbreak's alpha rather than baking it into the cached infections, so the loader applies each
    sample's own value and the alpha parametrisation can be changed without regenerating a single
    outbreak.  ⚠ THE JUSTIFICATION THAT USED TO BE QUOTED HERE HAS BEEN REVERSED.  This docstring
    previously cited §5l's "randomise the nuisances or the network memorises one scenario" as the
    live reason for the log-U(0.05, 0.20) draw.  The author's 2026-07-29 decision went the other
    way: alpha is now FIXED at 0.12 and so are the other five nuisances (gen_dataset_jhu.py's
    module docstring carries the argument, and override_alpha's below carries the specific one for
    alpha — it is a pure signal-to-noise knob, so randomising it 3x wider than the evidence only
    smears the r-SNR).  The randomised design survives as a control behind JHU_RANDOMISE=1.  The
    per-outbreak plumbing is kept because it is what makes that control one env var away, NOT
    because randomisation is the recommended design.  Passing a scalar `alpha` at construction is
    kept for the fixed-alpha checks.  Ascertainment enters K linearly, so the kernel is built
    alpha-free and scaled here.

    generator : optional torch.Generator, for a REPRODUCIBLE draw without disturbing the global
    RNG.  The validation pass must hold its observation fixed across epochs — a fresh draw there
    makes the val trace jitter for a reason unrelated to the encoder, and best-val checkpointing
    would then partly select on observation luck.  Reseeding globally instead would also reset
    the training stream every epoch and silently destroy the per-epoch augmentation.

    exact=False (default) draws O ~ Poisson(Inf @ K): one matmul plus one Poisson call, so the
    cost of redrawing every epoch is negligible.  Each contribution is Binomial(n, q) with
    q = alpha * p_d and max p_d = 0.0661, so q <= 0.0079 AT THE SHIPPED alpha = 0.12 (0.0063 at
    Pei's 0.0948, 0.0132 at the top of the retired log-U(0.05, 0.20) prior — the same inequality
    at three alphas, see module note 3).  The mean is exact under both laws; the Poisson variance
    is n*q against the binomial n*q(1-q), i.e. at most q/(1-q) = 0.80% high at alpha = 0.12.
    exact=True uses per-(source, destination) binomials instead, ~100x slower; use it once to
    check, not in the training loop.
    ⚠ NOT THE BINOMIAL REVIEWER POINT R3-2b ASKS ABOUT.  That one is the susceptible-depletion
    step — offspring drawn NB(n = r, p = r/(Rt + r)) and then binomially thinned by the local
    susceptible fraction (impmodel.py:270) — and it is implemented EXACTLY, with no Poisson
    approximation.  The approximation described here is the reporting step only.

    ⚠ MPS: torch 2.7 has no `aten::poisson` (or `aten::binomial`) kernel for Apple GPUs, so the
    sampling step falls back to CPU and the result is moved back.  The matmul stays on-device and
    the transfer is ~4 MB per batch of 16, so this costs nothing measurable — but it is why the
    layer, not the caller, owns the device juggling.
    """
    import torch
    Pt = torch.tensor(obs_matrix(B, T, TT, 1.0, kernel), dtype=torch.float32)   # alpha-free
    # ★ alpha_ratio: optional (T,) multiplier on the per-outbreak alpha, indexed by REPORTING day.
    # `None` or all-ones is bit-identical to the previous single-alpha behaviour.
    # ⚠ THE NORMALISATION DELIBERATELY DOES NOT UNDO IT.  `observe` returns log1p(o / a_out) with
    # a_out the per-outbreak SCALAR, so a suppressed phase-1 stays visibly suppressed in the
    # encoder's input.  Dividing by the per-day alpha instead would cancel the ramp exactly and
    # make the whole change a no-op.
    #
    # ★★★ alpha_index — WHICH DAY THE RAMP IS INDEXED BY.  Changed 2026-09-10 (PLAN §5h-11).
    #   "report" (DEFAULT, restored 2026-09-10 — see below): alpha_ratio[t] scales REPORTS landing
    #                          on window day t.  Whether a case is counted depends on testing and
    #                          reporting capacity around the day it is REPORTED, not the day the
    #                          person was infected; US testing expanded sharply through March 2020,
    #                          so this is the faithful model of a testing ramp.  `impmodel.observe`
    #                          now defaults to the same convention (PLAN §5h-14).
    #   "infection" (LEGACY): alpha_ratio[w] scales infections on WINDOW DAY w, burn-in days
    #                          clipped to w = 0.  This is `impmodel.observe`'s convention
    #                          (`p_obs = alpha_arr[clip(tt - B, 0, Tw-1)]`, impmodel.py:867), i.e.
    #                          the one every ws5/ws8/ws9 sweep and every calibration figure uses.
    #   "report" (LEGACY):     alpha_ratio[t] scales REPORTS landing on window day t.  What this
    #                          layer did until 2026-09-10, so every two-alpha checkpoint trained
    #                          before then used it.
    # ⛔ WHY IT MATTERS, and it is not a detail.  The report delay has mean 13.9 d, so of everything
    # generated by infections in window days 0-20, only **35.4 %** is REPORTED in days 0-20 and
    # **64.6 %** lands in days 21-55.  Under "report" indexing alpha_post therefore governs about
    # two-thirds of what the pre-lockdown epidemic produces, and "alpha_pre = the early phase" is
    # simply false.  Measured consequence (PLAN §5h-11): on identical outbreaks, moving alpha_post
    # 0.13 -> 0.125 — a 3.8 % change touching phase 2 only — moved `r_pre` by 21 % and `r_post` by
    # 46 %.  The two paths disagreeing also meant every phase-1 calibration ratio measured with the
    # sweeps did not describe what training conditioned on.
    # ⚠ THIS IS A BREAKING CHANGE FOR TWO-ALPHA CHECKPOINTS ONLY.  With alpha_ratio=None (every
    # flat-alpha arm) the vector is absent and both conventions are bit-identical no-ops.
    # Set JHU_ALPHA_INDEX=report to reproduce a pre-2026-09-10 two-alpha arm.
    alpha_index = (alpha_index or os.environ.get("JHU_ALPHA_INDEX", "report")).lower()
    if alpha_index not in ("infection", "report"):
        raise ValueError(f"alpha_index must be 'infection' or 'report'; got {alpha_index!r}")
    Rt_ratio = None          # applied on the REPORT axis (legacy)
    src_ratio = None         # applied on the INFECTION axis (default)
    if alpha_ratio is not None:
        v = torch.as_tensor(np.asarray(alpha_ratio, dtype=np.float32).reshape(-1))
        if v.numel() != T:
            raise ValueError(f"alpha_ratio must have length T={T}; got {v.numel()}")
        if alpha_index == "report":
            Rt_ratio = v
        else:
            # (TT,) on the source axis: window day w = s - B, burn-in clipped to w = 0, exactly as
            # impmodel.observe does.  Built here once so the hot loop stays a single multiply.
            idx = np.clip(np.arange(TT) - B, 0, T - 1)
            src_ratio = v[torch.as_tensor(idx, dtype=torch.long)]
    SAMPLE_ON_CPU = {"mps"}

    def _sample_dev(x, generator):
        if generator is not None:
            return generator.device
        return torch.device("cpu") if x.device.type in SAMPLE_ON_CPU else x.device

    def observe(x_true, alpha_b=None, generator=None):
        x = x_true.clamp(min=0)
        P = Pt.to(x.device)
        sdev = _sample_dev(x, generator)
        if alpha_b is None:
            a_out = a_step = torch.as_tensor(float(alpha), device=x.device, dtype=x.dtype)
        else:
            ab = alpha_b.to(x.device, x.dtype).reshape(-1)
            if ab.numel() != x.shape[0]:
                raise ValueError(f"alpha_b has {ab.numel()} entries for a batch of {x.shape[0]}")
            a_out = ab.reshape(-1, *([1] * (x.dim() - 1)))    # (batch,1,1) vs (batch,N,T)
            a_step = ab.reshape(-1, *([1] * (x.dim() - 2)))   # (batch,1)   vs (batch,N)
        if not exact:
            xs = x if src_ratio is None else x * src_ratio.to(x.device, x.dtype)
            lam = a_out * (xs @ P)
            if Rt_ratio is not None:
                lam = lam * Rt_ratio.to(lam.device, lam.dtype)   # broadcasts over the last (T) axis
            o = torch.poisson(lam.to(sdev), generator=generator).to(x.device)
        else:
            if Rt_ratio is not None or src_ratio is not None:
                raise NotImplementedError(
                    "alpha_ratio is not wired into the exact (binomial) branch — it would be "
                    "silently ignored, which is worse than failing.  Use exact=False.")
            o = torch.zeros(*x.shape[:-1], T, device=sdev, dtype=x.dtype)
            n = x.round().to(sdev)
            a_s = a_step.to(sdev) if torch.is_tensor(a_step) else a_step
            for s in range(TT):
                for t in range(T):
                    if float(P[s, t]) <= 0:
                        continue
                    q = torch.zeros_like(n[..., s]) + a_s * float(P[s, t])
                    o[..., t] += torch.binomial(n[..., s], q, generator=generator)
            o = o.to(x.device)
        return torch.log1p(o / a_out)            # same normalisation idea as Fig-5b's /0.15

    return observe


if __name__ == "__main__":
    # --- validate against the reference implementation used for all the Section 5j results
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "pei_comparison"))
    import impmodel as IL

    k = delay_kernel()
    print(f"delay kernel: APPLIED mean {np.sum(np.arange(len(k))*k):.2f} d = E[ceil(Gamma)] "
          f"(Pei's continuous Gamma mean = shape*scale = {DSHAPE*DSCALE:.2f} d; the +0.5 is the "
          f"ceiling to whole days, not a discrepancy), sd {np.sqrt(np.sum((np.arange(len(k)) - np.sum(np.arange(len(k))*k))**2 * k)):.2f} d, "
          f"mass {k.sum():.4f}")
    print(f"max p_d = {k.max():.4f} at d = {int(np.argmax(k))} d  ->  max alpha*p_d = "
          f"{ALPHA*k.max():.5f} at alpha = {ALPHA} (Pei parafit) / {0.12*k.max():.5f} at the "
          f"SHIPPED alpha = 0.12  -> binomial/multinomial gap negligible either way")
    rp = reportability(IL.T)
    print(f"reportability day 0/7/14/20: {rp[0]:.2f} {rp[7]:.2f} {rp[14]:.2f} {rp[20]:.2f}"
          f"   (Section 5e: 0.83 0.51 0.09 0.00);  UNWEIGHTED mean over the window {rp.mean():.3f}"
          f"  <-- NOT 'the reportability'; the mass-weighted figure is 0.047 "
          f"(results/repr_probe.json -> mass.jhu21), and x alpha=0.12 gives 0.57% surfacing")

    D = IL.load_all()
    P_win, P_burn = IL.build_mobility(0, D["pop"])
    iw = IL.make_import_weights(D["pop"], 1)
    B, M = 14, 200
    tot_ref, tot_new, cty_ref, cty_new = [], [], [], []
    for e in range(12):
        full = IL.simulate(0.5, B, 0.0, M, 0.175, P_win, P_burn, iw, D["pop"], D["Rt_win"],
                           D["seed3"], D["idx"], np.random.default_rng(300 + e),
                           mu_imp=11754.0 / M)
        a = IL.observe(full, B, ALPHA, np.random.default_rng(400 + e))
        b = observe_np(full, B, IL.T, np.random.default_rng(500 + e))
        tot_ref.append(a.sum()); tot_new.append(b.sum())
        cty_ref.append((a.sum(1) > 0).sum()); cty_new.append((b.sum(1) > 0).sum())
    print(f"\n  reference impmodel.observe : {np.median(tot_ref):>8,.0f} cases / "
          f"{np.median(cty_ref):>4.0f} counties")
    print(f"  this vectorised layer      : {np.median(tot_new):>8,.0f} cases / "
          f"{np.median(cty_new):>4.0f} counties")
    print(f"  ratio {np.median(tot_new)/np.median(tot_ref):.4f} "
          f"(should be ~1.00 up to realisation noise)")
