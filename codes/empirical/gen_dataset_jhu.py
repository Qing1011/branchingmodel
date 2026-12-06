#!/usr/bin/env python3
"""
gen_dataset_jhu.py <train|test> — JHU-matched training outbreaks.

Generates through the FULL forward pipeline (burn-in + ongoing importation + the real
time-varying mobility) and stores the TRUE infections over the whole run.  The observation
model is NOT baked in: it is applied on-the-fly in the training loader (obs_layer.py), the
Fig-5b pattern, so every epoch sees a fresh ascertainment + delay draw.  That is free
augmentation and is what teaches the encoder that the observation noise is irreducible.

★★ NUISANCES ARE FIXED (author's decision, 2026-07-29).  Everything except `r` is held at the
Section 5j matching configuration:

    B     = 14      burn-in days           M     = 200     importations in-window
    g     = 0.175   arrival acceleration   kappa = 1       foci prior pop^kappa
    S     = 13,000  total injected mass    alpha = 0.12    ascertainment (applied by the loader)
                    (7,000 at the legacy Feb-21 anchor — see the RE-CALIBRATED block)

⚠ S IS 13,000 SINCE 2026-08-26, and was 7,000 before it (never §5j's 11,754).  This header used to
say 11,754 while the code 80 lines below set a different number — the same file asserting two
values.  13,000 is the operating value at the CORRECTED Feb-23 anchor; 7,000 is the operating value
at the legacy Feb-21 anchor and is what the shipped N = 6300 training set was generated at.  Both
tables, and why the mapping had to be re-measured rather than rescaled, are in the ★ block above
RANDOMISE (search "RE-CALIBRATED 2026-08-26").

WHY THE EARLIER RANDOMISED DESIGN WAS WRONG.  Section 5l randomised all six on the argument that
fixing them lets the network memorise one scenario.  That argument ignores what these parameters
DO to the r signal.  `NB(n=r, p=r/(Rt+r))` has mean exactly Rt for every r, so r acts ONLY through
fluctuations — the model is inferring dispersion from burstiness (Section 5d).  But:

    M      sets mu_imp = S/M, i.e. whether the same mass arrives as many small introductions or
           few large ones.  That is a GRANULARITY knob -- the same channel r acts on.  Randomising
           M over 4x is close to randomising r's own signature.
    S, B   both set the epidemic SCALE (B especially: 14 extra days at R0 = 2.5 is ~2.5 extra
           generations, ~10x in final size).  Scale sets the signal-to-noise of every dispersion
           statistic, so randomising it randomises how detectable r is.
    alpha  after x = log1p(O/alpha) the mean is alpha-free and only the Poisson noise term scales
           -- a pure signal-to-noise knob (README section 5a).
    g      timing profile, well anchored: Pei's 1 -> 33 counties/day gives ln(33)/20 = 0.175, which
           is also the global Feb-2020 growth rate.
    kappa  a structural binary (population- vs metro-concentrated), not a smooth nuisance.

Section 5l's own k-NN measured the cost of randomising all six: LOO R2 on the reported scale
0.108 (fixed) -> 0.032 (randomised).  Randomisation was throwing away 70% of what little
information survives the observation model.

⚠ QUOTE THAT PAIR WITH ITS CONFIGURATION.  0.108 / 0.032 / ~70% were measured at §5l's OWN
configuration (S_tot = 11,754, alpha = 0.0948), not at this file's.  Re-measured at the SHIPPED
configuration (S_tot = 7,000, alpha = 0.12, n = 600, k = 12) the fixed-nuisance reported scale
scores LOO R2 = 0.191 against 0.462 on true infections — i.e. the observation model costs 59%
here, not §5l's 73% — because the r-SNR is linear in alpha and this run uses a larger one
(results/repr_probe.json -> continuous.jhu21.pilot12.r2, reconcile.jhu21, which grades the
overshoot `expected_high`, not a reproduction failure).  THE ~70% RANDOMISATION COST CANNOT BE
RESCALED: repr_probe.py measures no randomised-nuisance arm at the shipped configuration (all 13
representations are fixed-nuisance), so 0.032 survives only as a stored §5l constant.  Quote it
with "(§5l configuration: S_tot 11,754, alpha 0.0948)" attached or not at all.

THE PRICE, STATED HONESTLY.  The model is now conditional on the Section 5j scenario.  That is
defensible because that scenario is not arbitrary -- it is the one configuration shown to
reproduce the raw JHU record (1,654-2,055 cases vs 1,558; 265-312 counties vs 249) while beating
its matched zero-transmission null tenfold.  The check that it holds for the real input is the OOD
ratio eval_jhu.py already prints: phi'A^-1 phi against the held-out median.  If the real window
sits in-distribution there, the conditioning is not costing us.

To go back to a randomised design (or to run it as a control), set any of
    JHU_RANDOMISE=1                 randomise all six over the old priors
    JHU_B= JHU_M= JHU_G= JHU_KAPPA= JHU_S= JHU_ALPHA=      override individual fixed values
`nuisance_sensitivity.py` measures, per nuisance, how its prior swing compares with r's own.

ALIGNMENT.  Because B varies, every array is LEFT-PADDED with zeros to a common width
B_MAX + 21, so the scored window ALWAYS starts at column B_MAX.  The loader can therefore
call observe(x, B=B_MAX, T=21) uniformly and never needs per-sample bookkeeping.

Usage:  python gen_dataset_jhu.py <train|test>            (SHARD / NSHARDS for SLURM arrays)
        python gen_dataset_jhu.py <train|test> --combine
Env:    DATA_ROOT OUT_ROOT N_TRAIN G_MAX TAU R_SEED ES0 K_OBS
        JHU_RT_FILE / JHU_GI_PMF_FILE  -> optional Rt/GI closure pair, e.g. Rt_SenGI.csv and
                       GI_SenSEIR_pmf.csv for the Sen-infection matching generator.
        JHU_SEED_S / JHU_POST_KAPPA    -> optional burn-in source intensity and late-import
                       location prior. JHU_POST_KAPPA applies only from TAU_IMP onward.
        JHU_SEEDC_FILE / JHU_SEEDC_SCALE / JHU_SEEDC_START -> optional case-informed
                       county-day seed schedule. The schedule is injected as expected infections
                       through impmodel.simulate(seed_schedule=...), leaving the observation model
                       in the loader as before.
        JHU_WINDOW  -> the outbreak directory is $OUT_ROOT/$JHU_WINDOW_<which> (default "jhu").
                       It MUST match the window build_pt.py is called with, i.e. `jhu56` for the
                       two-phase chain — run_two_phase.sh exports it, hand-run steps must too.
        R_LO R_HI R_TEST N_RTEST  -> read via r_prior.py, which eval_jhu.py reads too (they used
                                     to disagree silently; see that file's header)
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os
import sys
import csv
import glob
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pei_comparison"))
import sim_lib as S
import impmodel as IL
import r_prior as RP

# TWO-PHASE MODE (TWO_PHASE_PLAN §4).  `JHU_TWO_PHASE=1` switches the label from log r to
# (log r_pre, log r_post) with the dispersion changing at window day `TAU_R`, and widens the window
# to `T_WIN`.  Defaults leave the shipped 21-day single-r design UNCHANGED in every respect.
#
#   T_WIN=56       the window.  NOT 42: the 13.9-day reporting delay leaves T=42 only 8 window-days
#                  where post-tau infections dominate the reports, against 22 at T=56 (§2).
#   TAU_R=21       the changepoint.  Window day 21 = Mar 15 on the dynamics clock, which reproduces
#                  the manuscript's own pre/post split (notebook 2.1 cell 36).  Arms at 16/26 (§9A).
#   TAU_IMP=21     where importation stops accelerating.  MUST be set for T_WIN > 21 — the bare
#   HALF_LIFE=13.5 exponential gives 469x the importation over 56 days.  See import_schedule.
TWO_PHASE = os.environ.get("JHU_TWO_PHASE", "0") == "1"
T_WIN = int(os.environ.get("T_WIN", "56" if TWO_PHASE else "21"))
B_MAX = 21
TAU_R = int(os.environ.get("TAU_R", "21"))
TAU_IMP = os.environ.get("TAU_IMP", "21" if T_WIN > 21 else "")
TAU_IMP = int(TAU_IMP) if TAU_IMP != "" else None
HALF_LIFE = os.environ.get("HALF_LIFE", "13.5" if T_WIN > 21 else "")
HALF_LIFE = float(HALF_LIFE) if HALF_LIFE != "" else None
# Applied only on window days at/after TAU_IMP.  One reproduces the historical taper; it is
# explicitly logged because it is a generation-time nuisance, not an observation-layer setting.
POST_IMPORT_SCALE = float(os.environ.get("POST_IMPORT_SCALE", "1"))
RT_FILE = os.environ.get("JHU_RT_FILE") or os.environ.get("RT_FILE")
GI_PMF_FILE = os.environ.get("JHU_GI_PMF_FILE") or os.environ.get("GI_PMF_FILE")
SEEDC_FILE = os.environ.get("JHU_SEEDC_FILE") or os.environ.get("SEEDC_FILE")
SEEDC_SCALE = float(os.environ.get("JHU_SEEDC_SCALE", "1" if SEEDC_FILE else "0"))
SEEDC_START = np.datetime64(os.environ.get("JHU_SEEDC_START", "2020-02-21"))
SEEDC_STOCHASTIC = os.environ.get("JHU_SEEDC_STOCHASTIC", "1") != "0"
# 2026-09-07 — CONCENTRATION of the case-informed allocation (branching_core PLAN §5h).
# 1.0 is the shipped design and a bit-exact no-op; > 1 gives the counties with the most reported
# cases proportionally MORE seed, < 1 flattens.  Motivation: the real pre-lockdown record is more
# CONCENTRATED than anything the simulator produces at any r (HANDOFF §3a), which is what leaves
# `r_pre` censored below the prior floor.  Measured locally at 4,200 seeds: power 1.5 moves the
# simulated case-field gini 0.9031 -> 0.9074 (real 0.9155) and the r-informative gate distance
# 3.11 -> 2.55, i.e. from just OUTSIDE its own 95 % null to inside, for 29 counties of reach.
# DECLARE THE POWER A PRIORI.  Choosing it by the resulting r_pre is fitting the nuisance to the
# target (HANDOFF §10.43e).  ⛔ And it deepens the §5c circularity — the seed design already comes
# from the JHU series being scored — so it must be stated in the limitations either way.
SEEDC_POWER = float(os.environ.get("JHU_SEEDC_POWER", "1"))
if SEEDC_POWER <= 0:
    raise SystemExit(f"JHU_SEEDC_POWER must be positive, got {SEEDC_POWER}")
SOURCE_MODE = os.environ.get("JHU_SOURCE_MODE", "wa2").strip().lower()
if SOURCE_MODE not in ("wa2", "seed3", "seed3_unit", "none"):
    raise SystemExit("JHU_SOURCE_MODE must be one of: wa2, seed3, seed3_unit, none")
N_TRAIN = int(os.environ.get("N_TRAIN", "6300"))
G_MAX = int(os.environ.get("G_MAX", "100"))       # realisations per fixed r, test set
R_SEED, ES0 = int(os.environ.get("R_SEED", "7")), int(os.environ.get("ES0", "1000"))
TAU = int(os.environ.get("TAU", "0"))             # mobility truncation threshold (NOT the changepoint)
K_OBS = int(os.environ.get("K_OBS", "0"))         # >0: also store K fixed observation draws
S_REF = 11754.0

if T_WIN > 21 and TAU_IMP is None:
    raise SystemExit(
        "REFUSING TO GENERATE: T_WIN=%d with no TAU_IMP.\n"
        "  The importation schedule accelerates as exp(0.175 t) and is only fitted over 20 days.\n"
        "  Left untapered over %d days it produces %.0fx the importation — at M=300 that is\n"
        "  ~140,703 events and ~3.3M imported infections, which is r-free noise that would\n"
        "  swamp the dispersion signal. Set TAU_IMP (and HALF_LIFE). See TWO_PHASE_PLAN §1.1."
        % (T_WIN, T_WIN, np.exp(0.175 * np.arange(T_WIN)).sum()
           / np.exp(0.175 * np.arange(21)).sum()))
if TWO_PHASE and not (0 < TAU_R < T_WIN):
    raise SystemExit(f"REFUSING TO GENERATE: TAU_R={TAU_R} must lie in (0, T_WIN={T_WIN})")

# The prior and the coverage grid now come from r_prior.py, which eval_jhu.py, calib_diagnostic.py
# and m_sweep.py also read.  They used to be set here (env) and hard-coded there, so generating at
# one prior and evaluating against another failed silently — see r_prior.py's header.  Defaults are
# unchanged, including the hand-chosen legacy grid.
R_LO, R_HI, R_TEST = RP.R_LO, RP.R_HI, RP.R_TEST
# r_post may carry its OWN, wider prior (R_LO2/R_HI2) — see r_prior.py's second block for why.
# Defaults to the r_pre prior, so the symmetric design is unchanged.
R_LO2, R_HI2, R_TEST2 = RP.R_LO2, RP.R_HI2, RP.R_TEST2

DEFAULT_DATA = (str(external_path('/insomnia001/depts/msph/users/qy2290/real_data_simulation'))
                if os.path.isdir(str(external_path('/insomnia001'))) else
                str(external_path('/Volumes/T7/Branching_data/real_simulation/training_seed3day_v2')))
DATA_ROOT = os.environ.get("DATA_ROOT", DEFAULT_DATA)
OUT_ROOT = os.environ.get("OUT_ROOT", os.path.join(os.getcwd(), "sim_out"))
# THE OUTBREAK DIRECTORY CARRIES THE WINDOW TAG (fixed 2026-08-15).  This used to be the literal
# `jhu_<which>`, while build_pt.py has always read `<window>_<which>` from its argv.  For the
# shipped 21-day pipeline both spell `jhu_train`, so the mismatch was invisible for every run to
# date — but the two-phase chain generates with JHU_WINDOW=jhu56 and builds with
# `build_pt.sh jhu56 train`, so generation landed in `jhu_train/` and the build looked in
# `jhu56_train/` and exited "labels.csv not found".  Nothing catches it before the array has
# already run: gen_dataset.sh drops the window tag (it passes only train|test to this script), and
# check_two_phase_chain.py fabricated its own `jhu56_train/` rather than generating one.
# The default keeps every existing set and every existing path spelled exactly as before.
WINDOW_TAG = os.environ.get("JHU_WINDOW", "jhu")

# True infections generated with parent-day Rt/mobility are not compatible with this corrected
# child-day DGP.  Leave an on-disk contract beside every generated JHU set so a partial rerun
# cannot silently mix old and new shards in the same directory.
DGP_CONTRACT = {
    "rt_timing": "instantaneous_child_infection_day_v1",
    "mobility_timing": "child_infection_day_v1",
    "dispersion_timing": "parent_cohort_day_v1",
}

LEGACY_BASE_FIELDS = ["idx", "r", "B", "M", "g", "kappa", "S", "alpha"]
BASE_FIELDS = LEGACY_BASE_FIELDS + ["seed_s", "post_kappa"]
FIELDS = list(BASE_FIELDS)
if TWO_PHASE:
    # `r` stays the FIRST field and means r_pre, so every existing reader that takes labels.csv's
    # r column keeps working and reads the pre-lockdown value. build_pt.py picks up r_post/tau via
    # CARRY only when they are present.
    FIELDS += ["r_post", "tau"]


def guard_dgp_contract(outdir):
    """Prevent a corrected shard from being mixed with legacy parent-day arrays."""
    marker = os.path.join(outdir, "dgp_contract.json")
    existing = glob.glob(os.path.join(outdir, "NewInf_*.npy.gz"))
    if os.path.exists(marker):
        with open(marker) as f:
            found = json.load(f)
        if found != DGP_CONTRACT:
            raise SystemExit(
                f"REFUSING TO MIX DGPs in {outdir}: {marker} is {found}, but this generator is "
                f"{DGP_CONTRACT}. Use a new OUT_ROOT/JHU_WINDOW and regenerate both sets.")
        return
    if existing:
        raise SystemExit(
            f"REFUSING TO MIX DGPs in {outdir}: found {len(existing)} existing NewInf arrays but "
            "no dgp_contract.json. They predate the offspring-day Rt/mobility correction. Use a "
            "new OUT_ROOT/JHU_WINDOW and regenerate both train and test sets.")
    tmp = f"{marker}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(DGP_CONTRACT, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, marker)


def reallocate_power(sch, power):
    """Re-split each day's national total over that day's SEEDED counties, weight ∝ mass**power.

    ★ The canonical rule, identical to `analysis/ws4_seeding_ood.reallocate` (branching_core PLAN
    §5h), reproduced here rather than imported because the analysis package is not on the cluster.
    `test_seedc_power.py` pins it to golden values measured with that implementation.

    Holds the daily national total and the seeded-county SET fixed, so the only thing that changes
    is how uneven the allocation is.  power = 1 is a bit-exact identity.

    ℹ Scaling and re-allocation COMMUTE — (c·m)^p normalised back to c·M gives the same array as
    m^p normalised to M then scaled by c — so it does not matter whether `scale` is applied before
    or after.  Shifting is per-column, so it commutes too.  That is why applying this to the
    already-aligned, already-scaled run-day schedule matches the local pipeline, which re-allocates
    the scaled schedule and shifts afterwards.
    """
    if power == 1.0:
        return sch
    out = np.zeros_like(sch)
    for t in range(sch.shape[1]):
        col = sch[:, t]
        tot = col.sum()
        if tot <= 0:
            continue
        nz = col > 0
        w = np.zeros_like(col)
        w[nz] = col[nz] ** power
        out[:, t] = w * (tot / w.sum())
    return out


def run_seed_schedule(seedc, scale, B, T_win, power=None):
    """Align a case-informed Seedc array to this simulator run's burn-in + scored window."""
    out = np.zeros((IL.N, B + T_win), dtype=float)
    window_start = np.datetime64(os.environ.get("PEI_WINDOW_START", str(IL.WINDOW_START)))
    offset = int((window_start - SEEDC_START) / np.timedelta64(1, "D"))
    for ti in range(B + T_win):
        seedc_day = offset + ti - B
        if 0 <= seedc_day < seedc.shape[1]:
            out[:, ti] = scale * seedc[:, seedc_day]
    return reallocate_power(out, SEEDC_POWER if power is None else power)


def write_dgp_config(outdir):
    """Record generation-time knobs that are not fully represented in labels.csv."""
    cfg = {
        "window_tag": WINDOW_TAG,
        "t_window": T_WIN,
        "two_phase": TWO_PHASE,
        "tau_r": TAU_R if TWO_PHASE else None,
        "tau_imp": TAU_IMP,
        "half_life": HALF_LIFE,
        "post_import_scale": POST_IMPORT_SCALE,
        "mobility_tau": TAU,
        "rt_file": RT_FILE,
        "gi_pmf_file": GI_PMF_FILE,
        "seedc_file": SEEDC_FILE,
        "seedc_scale": SEEDC_SCALE,
        "seedc_power": SEEDC_POWER,
        "seedc_start": str(SEEDC_START),
        "seedc_stochastic": SEEDC_STOCHASTIC,
        "source_mode": SOURCE_MODE,
        "fixed_nuisance": FIXED,
        "randomise": RANDOMISE,
        "dgp_contract": DGP_CONTRACT,
    }
    tmp = os.path.join(outdir, f"dgp_config.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, os.path.join(outdir, "dgp_config.json"))


### nuisances — FIXED at the Section 5j matching configuration unless JHU_RANDOMISE=1
#
# S = 7,000, NOT Section 5j's 11,754 (author's decision 2026-07-29; `recalib_stot.py`).
#   11,754 was solved by sweep_import.py so the median TRUE 21-day total hits Pei's 389,035, at
#   alpha = 0.0948, and S_REF took the TOP of the 9,304-11,754 range that solve produced.  Two
#   things then changed: alpha is now 0.12 (reported cases scale linearly in alpha, +27%) and the
#   top of the range is ~26% above its bottom.  Measured at the fixed config, 150 reps:
#
#       S_tot      median reported cases     percentile of the observed 1,558
#        5,000            1,194                        75%
#        6,500            1,402                        57%
#        8,000            1,790                        35%
#       11,754            2,788  (+79%)                 9%     <- the older value
#
#   A training set whose median is 79% above the observation puts the real input in its lower
#   tail — the same off-manifold geometry that made p1 extrapolate.  Interpolating for the median
#   gives 7,101 and for the 50th percentile 6,977, so 7,000.
#
# RE-CALIBRATED 2026-08-26 -> S_tot = 13,000 (HANDOFF §10.54).  The table above is at the
#   LEGACY Feb-21 anchor (target 1,558) AND the legacy NMM mobility.  Both moved: the window is now
#   Feb 23 - Mar 14 (target 2,860) and the mobility is A_t_rebuilt_2020-02-23_56d.pt, so the whole
#   S -> reported-cases mapping had to be re-measured, not rescaled.  150 reps/point, same fixed
#   config, r probe 0.5 (`recalib_stot.py`; results/recalib_stot_2020-02-23.json):
#
#       S_tot      median reported cases     percentile of the observed 2,860
#       11,000            2,490                        60%
#       13,000            2,850   <- CHOSEN            51%   median 95% CI [2,686, 3,024] covers it
#       15,000            3,328                        39%
#       17,000            4,120                        23%
#       19,000            4,384                        17%
#       22,000            4,852                        11%
#
#   Interpolated optimum 13,044 -> 13,000.  Sanity: the target rose x1.836 and S_tot x1.86, i.e.
#   near-proportional, as expected while reported cases scale ~linearly in injected mass.

#   JHU_S=7000 with PEI_WINDOW_START=2020-02-21, or JHU_S=13000 with the Feb-23 default.
#

#   alpha = 0.0948 against Pei's infection total; the training set is a separate object whose job
#   is to SPAN the observation.  (b) `total` is the weakest r-channel measured — SNR 0.34 with a
#   bootstrap CI covering zero (`r_signal_probe.py`) — so anchoring the injected mass on the
#   observed total costs nothing in identifiability.
RANDOMISE = os.environ.get("JHU_RANDOMISE", "0") == "1"
S_FIXED_DEFAULT = 13000.0   # ★ 2026-08-26: was 7,000 (legacy Feb-21 anchor); see above

# which made `JHU_KAPPA=0.5` die on `int("0.5")` before a single outbreak was generated, and the
# weight table twenty lines below only precomputed kappa in {1, 2} so it would have raised KeyError
# even if the cast had survived.  Nothing about the model needs kappa to be an integer:
# `make_import_weights` just raises pop to that power, and `kappa_test.json` already probes
# 0, 0.25, 0.5, 0.75, 1 — it was only ever an accident of the two-value {population, metro} framing.
# This unblocks the kappa = 0.5 arm (NEXT_AGENT §5 item 6, projected width x41 -> x34).
FIXED_KAPPA = float(os.environ.get("JHU_KAPPA", 1))
FIXED = dict(B=int(os.environ.get("JHU_B", 14)),
             M=int(os.environ.get("JHU_M", 200)),
             g=float(os.environ.get("JHU_G", 0.175)),
             kappa=FIXED_KAPPA,
             seed_s=float(os.environ.get("JHU_SEED_S", 0)),
             post_kappa=float(os.environ.get("JHU_POST_KAPPA", FIXED_KAPPA)),
             S=float(os.environ.get("JHU_S", S_FIXED_DEFAULT)),
             alpha=float(os.environ.get("JHU_ALPHA", 0.12)))


def draw_nuisance(rng):
    """Only `r` varies between outbreaks now — see the module docstring for why.

    The signature keeps `rng` so the randomised design remains one env var away, and so the
    per-outbreak stream stays indexed identically whichever mode is used.
    """
    if not RANDOMISE:
        return dict(FIXED)
    return dict(B=int(rng.integers(7, B_MAX + 1)), M=int(rng.integers(100, 401)),
                g=float(rng.uniform(0.10, 0.25)), kappa=float(rng.integers(1, 3)),
                seed_s=0.0, post_kappa=float(rng.integers(1, 3)),
                S=float(S_REF * np.exp(rng.uniform(np.log(0.6), np.log(1.7)))),
                alpha=float(np.exp(rng.uniform(np.log(0.05), np.log(0.20)))))


def combine(outdir):
    rows = []
    for pf in sorted(glob.glob(os.path.join(outdir, "labels_part_*.csv"))):
        rows += [r for r in csv.reader(open(pf)) if r and r[0] != "idx"]
    rows.sort(key=lambda r: int(r[0]))

    # The generation ARRAY has JHU_TWO_PHASE=1 in its --export, so its rows carry r_post and tau;
    # a later `gen_dataset.sh jhu56 train --combine` typed into a login shell (which is exactly how
    # the arm-C sweep gets combined) does not, so FIELDS would be the 8-column base while the rows
    # are 10 wide. csv.writer does not care — it writes both — and the result is a labels.csv whose
    # LAST TWO COLUMNS HAVE NO NAMES. Every reader here is a csv.DictReader, so r_post would simply
    # not exist, and score_taper_sweep.py would silently fall back to scoring the footprint alone.
    # Take the width from the rows, which cannot be misconfigured after the fact.
    fields = FIELDS
    if rows:
        widths = {len(r) for r in rows}
        if len(widths) > 1:
            raise SystemExit(f"[combine] ragged parts in {outdir}: row widths {sorted(widths)}")
        ncol = widths.pop()
        if ncol != len(fields):
            cand = {len(LEGACY_BASE_FIELDS): LEGACY_BASE_FIELDS,
                    len(LEGACY_BASE_FIELDS) + 2: LEGACY_BASE_FIELDS + ["r_post", "tau"],
                    len(BASE_FIELDS): BASE_FIELDS,
                    len(BASE_FIELDS) + 2: BASE_FIELDS + ["r_post", "tau"]}.get(ncol)
            if cand is None:
                raise SystemExit(
                    f"[combine] rows in {outdir} are {ncol} columns wide and no known header has "
                    f"that width (base {len(BASE_FIELDS)}, two-phase {len(BASE_FIELDS) + 2}).")
            print(f"[combine] ⚠ rows are {ncol} columns but JHU_TWO_PHASE="
                  f"{'1' if TWO_PHASE else '0'} implies {len(fields)} — writing the {ncol}-column "
                  f"header the DATA calls for: {','.join(cand)}")
            fields = cand
    with open(os.path.join(outdir, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(fields); w.writerows(rows)
    print(f"[combine] wrote labels.csv with {len(rows)} rows ({len(fields)} fields: "
          f"{','.join(fields)}) -> {outdir}")


def main():
    which = sys.argv[1]
    assert which in ("train", "test")
    outdir = os.path.join(OUT_ROOT, f"{WINDOW_TAG}_{which}")
    os.makedirs(outdir, exist_ok=True)
    guard_dgp_contract(outdir)
    if len(sys.argv) > 2 and sys.argv[2] == "--combine":
        combine(outdir); return
    write_dgp_config(outdir)

    rng0 = np.random.default_rng(R_SEED)
    # tasks are (idx, r_pre, r_post_or_None, seed)
    if which == "train":
        r_values = np.exp(rng0.uniform(np.log(R_LO), np.log(R_HI), N_TRAIN))
        if TWO_PHASE:
            # r_pre and r_post drawn INDEPENDENTLY so the training set spans the joint space.

            # the shipped defaults do NOT (r_post is log-U[0.025, 5] against r_pre's [0.025, 2]),
            # giving P(r_post > r_pre) = 0.586. r_prior.describe2() prints the live value — quote
            # THAT next to the posterior, never a remembered 0.5 (TWO_PHASE_PLAN §4).
            r2 = np.exp(rng0.uniform(np.log(R_LO2), np.log(R_HI2), N_TRAIN))
            tasks = [(i, float(a), float(b), ES0 + i)
                     for i, (a, b) in enumerate(zip(r_values, r2))]
        else:
            tasks = [(i, float(r), None, ES0 + i) for i, r in enumerate(r_values)]
    elif TWO_PHASE:
        # 2-d coverage grid.  NOT the 21x21x100 outer product (44,100 outbreaks, 7x the training
        # set): the SAME R_TEST rungs on both axes with fewer reps per cell, which costs the same
        # as the 1-d grid and gives more reps per COVERAGE ROW (the marginal is what is reported).
        # 10 x 10 x 20 = 2,000 outbreaks -> 200 reps behind every per-r_pre and per-r_post row.
        g2 = int(os.environ.get("G_MAX2", "20"))
        tasks, i = [], 0
        for si, a in enumerate(R_TEST):
            for sj, b in enumerate(R_TEST2):          # r_post rungs come from ITS OWN grid
                for gi in range(g2):
                    tasks.append((i, float(a), float(b),
                                  ES0 + (si * len(R_TEST2) + sj) * 100000 + gi)); i += 1
    else:
        tasks, i = [], 0
        for si, r in enumerate(R_TEST):
            for gi in range(G_MAX):
                tasks.append((i, float(r), None, ES0 + si * 100000 + gi)); i += 1
    # nuisance draws come from ONE stream indexed by idx, so shards agree exactly
    nui = [draw_nuisance(np.random.default_rng(R_SEED * 7919 + idx)) for idx, _, _, _ in tasks]

    shard, nsh = int(os.environ.get("SHARD", "-1")), int(os.environ.get("NSHARDS", "1"))
    mine = list(range(len(tasks))) if shard < 0 else list(range(shard, len(tasks), nsh))

    if RANDOMISE:
        mode = "RANDOMISED over the old priors (control run)"
    else:
        mode = ("FIXED at the section-5j config ("
                + ", ".join(f"{k}={v:g}" for k, v in FIXED.items())
                + ") -> ONLY r varies between outbreaks")
    print(f"[jhu/{which}] tau={TAU}  {len(tasks)} outbreaks, {len(mine)} in this shard "
          f"(SHARD={shard}/{nsh});  arrays left-padded to (3142, {B_MAX + T_WIN})", flush=True)
    print(f"[jhu/{which}] nuisances {mode}", flush=True)
    # Echo the window/label design. §10 gate 1 reads exactly these lines: a wrong window or a
    # missing taper is otherwise completely silent until the model is trained.
    if TWO_PHASE:
        print(f"[jhu/{which}] TWO-PHASE: T_WIN={T_WIN}, changepoint TAU_R={TAU_R} "
              f"(r_pre on window days 0..{TAU_R-1}, r_post on {TAU_R}..{T_WIN-1}); "
              f"label = (log r_pre, log r_post)", flush=True)
    else:
        print(f"[jhu/{which}] SINGLE-PHASE: T_WIN={T_WIN}, label = log r", flush=True)
    print(f"[jhu/{which}] importation: M is over the first 21 window days; "
          f"tau_imp={TAU_IMP}, half_life={HALF_LIFE}, post_import_scale={POST_IMPORT_SCALE}",
          flush=True)
    if RT_FILE or GI_PMF_FILE:
        print(f"[jhu/{which}] closure inputs: RT_FILE={RT_FILE or '<default Rt_real.csv>'}; "
              f"GI_PMF_FILE={GI_PMF_FILE or '<historical continuous GI>'}", flush=True)
    if SEEDC_FILE:
        print(f"[jhu/{which}] case-informed seed schedule: file={SEEDC_FILE}; "
              f"scale={SEEDC_SCALE:g}; start={SEEDC_START}; stochastic={SEEDC_STOCHASTIC}; "
              f"power={SEEDC_POWER:g}"
              + ("" if SEEDC_POWER == 1.0 else "  <-- CONCENTRATING re-allocation, PLAN §5h"),
              flush=True)
    print(f"[jhu/{which}] initial source mode: {SOURCE_MODE}; "
          f"source scale JHU_SEED_S={FIXED['seed_s']:g}", flush=True)
    # The prior is baked into labels.csv and is invisible downstream — a train set drawn on
    # [0.025, 2] and one drawn on [0.025, 20] differ in no other way.  Same reasoning as the M
    # echo added 2026-08-01; put it in the log.
    print(f"[jhu/{which}] prior: {RP.describe()}", flush=True)
    if TWO_PHASE:
        print(f"[jhu/{which}] {RP.describe2()}", flush=True)
    # And the OUTPUT DIRECTORY, by name.  It is `<JHU_WINDOW>_<which>` and build_pt.py reads
    # `<its argv window>_<which>`: if the two disagree the array runs to completion and the build
    # then exits "labels.csv not found".  Printing it makes the disagreement a grep, not a cycle.
    print(f"[jhu/{which}] outdir: {outdir}   (JHU_WINDOW={WINDOW_TAG} -> build with "
          f"`build_pt.sh {WINDOW_TAG} {which}`)", flush=True)
    t0 = time.time()
    # pop comes from load_all() (i.e. codes/real_simulation/pop_new.csv, the same file impmodel
    # uses everywhere else).  The previous `np.loadtxt(DATA_ROOT/pop_new.csv)` crashed: DATA_ROOT
    # holds only the assembled .pt tensors, not the raw inputs.
    Dd = IL.load_all(T_window=T_WIN)
    pop = Dd["pop"]
    Rt_win = Dd["Rt_win"]
    if SOURCE_MODE == "seed3":
        source_seed = Dd["seed3"]
    elif SOURCE_MODE == "seed3_unit":
        source_seed = (Dd["seed3"] > 0).astype(float)
    elif SOURCE_MODE == "none":
        source_seed = np.zeros(IL.N, dtype=float)
    else:
        source_seed = None
    if RT_FILE:
        Rt_win = np.loadtxt(RT_FILE)
        if Rt_win.ndim == 1:
            Rt_win = Rt_win[:, None]
        if Rt_win.shape[0] < T_WIN or Rt_win.shape[1] not in (1, IL.N):
            raise SystemExit(f"RT_FILE={RT_FILE} must have >= {T_WIN} rows and 1 or {IL.N} columns, "
                             f"got {Rt_win.shape}")
    gi_pmf = None
    if GI_PMF_FILE:
        raw = np.loadtxt(GI_PMF_FILE, delimiter=",", skiprows=1)
        gi_pmf = raw[:, 1] if raw.ndim == 2 else raw
    seed_schedules = {}
    if SEEDC_FILE:
        if SEEDC_SCALE < 0:
            raise SystemExit(f"JHU_SEEDC_SCALE must be non-negative, got {SEEDC_SCALE}")
        seedc = np.load(SEEDC_FILE)
        if seedc.ndim != 2 or seedc.shape[0] != IL.N:
            raise SystemExit(f"JHU_SEEDC_FILE={SEEDC_FILE} has shape {seedc.shape}, "
                             f"expected ({IL.N}, days)")
        for b in sorted({int(n["B"]) for n in nui}):
            seed_schedules[b] = run_seed_schedule(seedc, SEEDC_SCALE, b, T_WIN)
        total_mass = {b: float(v.sum()) for b, v in seed_schedules.items()}
        print(f"[jhu/{which}] seed schedules prepared for B={sorted(seed_schedules)}; "
              f"expected mass={{{', '.join(f'{b}: {total_mass[b]:.0f}' for b in sorted(total_mass))}}}",
              flush=True)
    # The mobility networks are already generated and never change — point A_T_PT at the
    # assembled tensor (A_t.pt is 56 steps, A_t_1.pt is 21) instead of re-reading the 5.5 GB HDF5.
    P_win, P_burn = IL.build_mobility(TAU, pop, verbose=True, T_window=T_WIN)
    # Build the weight table over the kappas this run ACTUALLY draws, not the hard-coded {1, 2}.
    # Under the fixed design that is one entry; under JHU_RANDOMISE it is {1, 2} as before; and a
    # fractional JHU_KAPPA now simply works instead of raising KeyError. (3142-vector per entry.)
    import_kappas = {n["kappa"] for n in nui} | {n["post_kappa"] for n in nui}
    IMPW = {k: IL.make_import_weights(pop, k) for k in sorted(import_kappas)}
    print(f"[jhu/{which}] importation foci prior: pop^kappa for kappa in "
          f"{[f'{k:g}' for k in IMPW]}", flush=True)
    print(f"[jhu/{which}] inputs loaded in {time.time()-t0:.0f}s", flush=True)

    rows, t0 = [], time.time()
    for j, k in enumerate(mine):
        idx, r, r_post, es = tasks[k]
        n = nui[k]
        full = IL.simulate(r, n["B"], n["seed_s"], n["M"], n["g"], P_win, P_burn,
                           IMPW[n["kappa"]], pop, Rt_win, Dd["seed3"], Dd["idx"],
                           np.random.default_rng(es),
                           mu_imp=(0.0 if n["M"] == 0 else n["S"] / n["M"]),
                           T_window=T_WIN, r_post=r_post,
                           tau=(TAU_R if r_post is not None else None),
                           tau_imp=TAU_IMP, half_life=HALF_LIFE,
                           post_import_scale=POST_IMPORT_SCALE, gi_pmf=gi_pmf,
                           post_imp_w=(None if n["post_kappa"] == n["kappa"]
                                       else IMPW[n["post_kappa"]]),
                           seed_schedule=seed_schedules.get(int(n["B"])),
                           seed_schedule_stochastic=SEEDC_STOCHASTIC,
                           source_seed=source_seed)
        pad = np.zeros((full.shape[0], B_MAX - n["B"]))
        arr = np.concatenate([pad, full], axis=1)          # window starts at column B_MAX
        assert arr.shape[1] == B_MAX + T_WIN, arr.shape
        S.save_gz(os.path.join(outdir, f"NewInf_{idx}.npy.gz"), arr)
        if K_OBS > 0:                                       # fixed draws: test set / variance split
            obs = np.stack([IL.observe(arr, B_MAX, n["alpha"],
                                       np.random.default_rng(es * 131 + q), T_window=T_WIN)
                            for q in range(K_OBS)])
            S.save_gz(os.path.join(outdir, f"Obs_{idx}.npy.gz"), obs)
        # `:g` keeps kappa = 1 writing as "1", so labels.csv stays byte-identical to every file
        # generated before kappa became a float, while 0.5 now round-trips as "0.5".
        row = [idx, f"{r:.6g}", n["B"], n["M"], f"{n['g']:.4f}", f"{n['kappa']:g}",
               f"{n['S']:.1f}", f"{n['alpha']:.4f}", f"{n['seed_s']:.1f}",
               f"{n['post_kappa']:g}"]
        if TWO_PHASE:
            row += [f"{r_post:.6g}", TAU_R]
        rows.append(row)
        if (j + 1) % 25 == 0 or j + 1 == len(mine):
            el = time.time() - t0
            print(f"  {j+1}/{len(mine)}  {el/(j+1):.2f}s/outbreak  "
                  f"eta {el/(j+1)*(len(mine)-j-1)/60:.0f} min", flush=True)

    lf = (os.path.join(outdir, "labels.csv") if shard < 0
          else os.path.join(outdir, f"labels_part_{shard}.csv"))
    with open(lf, "w", newline="") as f:
        w = csv.writer(f); w.writerow(FIELDS); w.writerows(rows)
    print(f"[jhu/{which}] done in {(time.time()-t0)/60:.1f} min -> {lf}", flush=True)


if __name__ == "__main__":
    main()
