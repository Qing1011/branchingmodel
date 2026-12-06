"""
Real-data training simulator — the manuscript's branching process, with both bugs fixed.

Replaces `codes/real_simulation/branching_sim_real{,_p2}.py`.  Three differences from the
shipped originals, all deliberate and all documented in HANDOFF Section 8:

  1. SUSCEPTIBLE DEPLETION WAS A NO-OP (read-before-write).  `pop_immu` was computed from
     `TotInf[:, ti]` at the TOP of iteration ti, but `TotInf[:, ti]` was only assigned at the
     BOTTOM of the same iteration, so it was still 0 and immunity was pinned at 1 for every
     ti >= 1.  Here the cumulative update runs at the top.  Safe because arrivals are always
     scheduled at ceil(latency + v*infectious + ti) >= ti+1, so NewInf[:, ti] is final when
     iteration ti begins (verified over 5e6 draws in pei_comparison/validate_fix.py).
     Impact: negligible for p1 (max attack rate ~3%), but the unfixed p2 produced counties
     with a 185% attack rate and 49% too many infections.

  2. round(NB x immunity) IS A BIASED OPERATOR, r-DEPENDENTLY SO (-3.7% at r=0.1, -13.3% at
     r=2, at immunity 0.5) — an r-dependent bias in a method whose whole purpose is to infer r.
     Replaced by rng.binomial(sam, immunity), which is exactly unbiased.  This is the spatial
     analogue of the rounding -> binomial change already made for Fig 5b (reviewer R3-2b).

  3. SEEDING.  The shipped p1 `main()` does `NewInf[:, 0] = Initials_inf` while seed_real.csv
     is (3142, 2) — it raises ValueError and cannot have produced the existing training set.
     p2 does the right thing (`NewInf[:, :2] = Initials_inf`), and p1's own commented-out lines
     show that was the intent, so both windows seed across the file's TWO columns here
     (day 0: 179 infections, day 1: 274, over 3 WA/CA counties; 453 total).

PERFORMANCE.  The originals draw each offspring's destination with its own
`rng.choice(arange(3142), p=WM[:, o])` call — ~31 us each, i.e. hours per p2 outbreak.  Here
destinations are grouped by origin and drawn by inverse-CDF with one vectorised searchsorted
per unique origin: same distribution, ~1000x faster.  (Validated against the shipped per-event
code in pei_comparison/jhu/test_c.py.)  The RNG stream therefore differs from the originals;
these datasets are regenerated from scratch, not reproduced draw-for-draw.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import os
import gzip
import numpy as np
import h5py

N_FIPS = 3142
Z_, ZB_, D_, DB_ = 3.0, 1.0, 5.0, 1.0      # latency Gamma(3,1); infectious period Gamma(5,1)



def load_inputs(data_root, T):
    """Returns (col_cdfs, pop, Rtx) with the mobility already reduced to per-origin CDFs.

    WM is (T, 3142, 3142) column-stochastic — WM[:, o] is the destination distribution for
    residents of origin o.  Read one day at a time: the dense array for T=56 is 4.4 GB, the
    nonzero-only CDFs are ~0.4 GB.
    """
    pop = np.loadtxt(os.path.join(data_root, "pop_new.csv"))
    Rtx = np.loadtxt(os.path.join(data_root, "Rt_real.csv"))[:T]
    assert Rtx.shape == (T, N_FIPS), f"Rt_real.csv must be T x N, got {Rtx.shape}"

    col_cdfs = []
    with h5py.File(os.path.join(data_root, "NMM_t_3142.hdf5"), "r") as f:
        for ti in range(T):
            W = f["WM"][ti].astype(np.float64)
            day = []
            for loc in range(N_FIPS):
                c = W[:, loc]
                nz = np.nonzero(c)[0]
                if len(nz) == 0:
                    day.append((None, None))
                else:
                    cum = np.cumsum(c[nz])
                    day.append((nz, cum / cum[-1]))
            col_cdfs.append(day)
    return col_cdfs, pop, Rtx


def load_seed(data_root, mode="day0"):
    """seed_real.csv is (3142, 2) — 453 infections over 3 counties, columns summing 179 / 274.

    ⚠ The two shipped simulators disagree about what those columns mean, and p1's cannot run,
    so this is a documented CHOICE rather than a reproduction:

      day0   (default) — both columns summed onto day 0: 453 infections at t=0.
                         Matches p1's ACTIVE line `NewInf[:, 0] = Initials_inf` (the two-day
                         lines directly above it are commented out), matches REFERENCE Section 3
                         ("seed_real.csv, sum 453, 3 counties: King WA 359, Santa Clara 84,
                         Snohomish 10"), and reproduces the existing training set's footprint
                         (~1,600 counties / ~350k infections at 21 d).
      twoday          — columns placed on days 0 and 1, which is what p2's active code does
                         (`NewInf[:, :initial_days] = Initials_inf`).  Delaying 60% of the seed
                         by one day costs ~30% of the 21-day total (247k / ~1,330 counties) and
                         does NOT match the existing set.

    Use `day0` unless you deliberately want to change the DGP; state the choice in the Methods.
    """
    s = np.loadtxt(os.path.join(data_root, "seed_real.csv"), delimiter=",")
    if s.ndim == 1:
        s = s[:, None]
    if mode == "day0":
        return s.sum(1)[:, None]
    if mode == "twoday":
        return s
    raise ValueError(f"unknown seed mode {mode!r} (expected 'day0' or 'twoday')")



def simulate(T, seed_mat, pop, Rtx, col_cdfs, r_t, rng, gi_pmf=None):
    """One outbreak.  r_t is per-day dispersion, length T (constant for p1, two-phase for p2).

    ``Rtx`` is an instantaneous (Cori/EpiEstim) Rt, so a child infected on day ``ft`` uses
    ``Rtx[ft]`` and ``col_cdfs[ft]``.  Parent-level NB dispersion remains indexed by the parent
    infection day.  The rejection envelope below is exactly equivalent to a Gamma-frailty
    offspring process with E[N(parent at ti -> child at ft)] = Rtx[ft] * w[ft-ti].

    ``gi_pmf`` optionally supplies that daily ``w`` directly, with ``gi_pmf[s]`` equal to the
    probability of a child delay of ``s`` days and ``gi_pmf[0] == 0``.  It is needed when a
    training regeneration uses a different Rt/GI pair, such as the Sen-SEIR closure pair.  When
    omitted, the historical continuous delay draw is retained exactly.
    """
    NewInf = np.zeros((N_FIPS, T))
    TotInf = np.zeros((N_FIPS, T))
    Rtx = np.asarray(Rtx, dtype=float)
    if Rtx.ndim == 1:
        Rtx = np.broadcast_to(Rtx[:T, None], (T, N_FIPS))
    if Rtx.ndim != 2 or Rtx.shape[0] < T or Rtx.shape[1] != N_FIPS:
        raise ValueError(f"Rtx must be (>= {T}, {N_FIPS}) or a length-{T} national vector, "
                         f"got {Rtx.shape}")
    if np.any(Rtx[:T] < 0):
        raise ValueError("Rtx must be non-negative")
    if gi_pmf is not None:
        gi_pmf = np.asarray(gi_pmf, dtype=float).reshape(-1)
        if len(gi_pmf) < 2 or not np.isfinite(gi_pmf).all() or np.any(gi_pmf < 0):
            raise ValueError("gi_pmf must be a finite, non-negative lag PMF with at least lag 1")
        if not np.isclose(gi_pmf[0], 0.0, atol=1e-12):
            raise ValueError("gi_pmf[0] must be zero: same-day transmission is not supported")
        if not np.isclose(gi_pmf.sum(), 1.0, atol=1e-10):
            raise ValueError(f"gi_pmf must sum to 1, got {gi_pmf.sum():.12g}")
        gi_lags = np.flatnonzero(gi_pmf > 0)
        gi_lags = gi_lags[gi_lags > 0]
        if not len(gi_lags):
            raise ValueError("gi_pmf has no positive-delay mass")
        gi_probs = gi_pmf[gi_lags]
    future_cap = np.zeros((T, N_FIPS), dtype=float)
    if gi_pmf is None and T > 1:
        future_cap[:-1] = np.maximum.accumulate(Rtx[:0:-1], axis=0)[::-1]
    elif gi_pmf is not None:
        for ti in range(T - 1):
            valid_lags = gi_lags[ti + gi_lags < T]
            if len(valid_lags):
                future_cap[ti] = Rtx[ti + valid_lags].max(axis=0)
    k = min(seed_mat.shape[1], T)
    NewInf[:, :k] = seed_mat[:, :k]

    for ti in range(T):

        TotInf[:, ti] = (TotInf[:, ti - 1] if ti > 0 else 0) + NewInf[:, ti]
        immu = np.clip(1.0 - TotInf[:, ti] / pop, 0.0, 1.0)

        n = NewInf[:, ti].astype(np.int64)
        act = np.nonzero(n)[0]
        if not len(act) or ti == T - 1:
            continue

        r_now = float(r_t[ti])
        origins = np.repeat(act, n[act])
        cap_now = future_cap[ti]
        p_cap = np.ones(N_FIPS, dtype=float)
        positive_cap = cap_now > 0
        p_cap[positive_cap] = r_now / (cap_now[positive_cap] + r_now)

        off = rng.binomial(rng.negative_binomial(r_now, p_cap[origins]), immu[origins])
        keep = off > 0
        if not keep.any():
            continue

        o_ev = np.repeat(origins[keep], off[keep])
        K = len(o_ev)
        if gi_pmf is None:
            ft = np.ceil(rng.gamma(Z_, ZB_, K) + rng.random(K) * rng.gamma(D_, DB_, K) + ti
                         ).astype(np.int64)
        else:
            ft = ti + rng.choice(gi_lags, size=K, p=gi_probs)
        ok = ft <= T - 1
        if not ok.any():
            continue
        o_ev, ft = o_ev[ok], ft[ok]
        keep = rng.random(len(o_ev)) < np.clip(Rtx[ft, o_ev] / cap_now[o_ev], 0.0, 1.0)
        if not keep.any():
            continue
        o_ev, ft = o_ev[keep], ft[keep]

        order = np.lexsort((o_ev, ft))
        o_s, ft_s = o_ev[order], ft[order]
        starts = np.flatnonzero(np.r_[True, (ft_s[1:] != ft_s[:-1]) | (o_s[1:] != o_s[:-1])])
        bounds = np.append(starts, len(o_s))
        dests = np.empty(len(o_s), dtype=np.int64)
        for j in range(len(starts)):
            a, b = bounds[j], bounds[j + 1]
            cols = col_cdfs[int(ft_s[a])]
            loc = int(o_s[a])
            nz, cum = cols[loc]
            dests[a:b] = loc if nz is None else nz[np.searchsorted(cum, rng.random(b - a))]
        np.add.at(NewInf, (dests, ft_s), 1)

    return NewInf


def r_schedule(window, r, T, r_pre=None, pre_days=21):
    """p1: constant r.  p2: r_pre for the first 21 days, then r (the post-lockdown value)."""
    if window == "p1":
        return np.full(T, float(r))
    if r_pre is None:
        raise ValueError("p2 needs an explicit --r-pre; it must not be hardcoded (see README)")
    r_t = np.full(T, float(r))
    r_t[:min(pre_days, T)] = float(r_pre)
    return r_t


def save_gz(path, arr):
    with gzip.open(path, "wb") as f:
        np.save(f, arr.astype(np.int32))
