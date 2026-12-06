#!/usr/bin/env python3
"""
build_pt.py <p1|p2|jhu> <train|test> — assemble the .npy.gz outbreaks into the torch_geometric
dataset the trainer consumes, plus the mobility tensor A_t saved ONCE separately.

  -> <OUT_ROOT>/simulation_real_<window>_<set>.pt      list[Data(x=(N,Tx) float32, y=log r)]
  -> <OUT_ROOT>/A_t_<window>.pt                        (T_A, N, N) float32

Mirrors codes/real_simulation/create_training_timevarying.py, with three changes:
  - reads labels.csv (continuous r) instead of walking a fixed r_list of directories;
  - writes via a temp file + os.replace, for NFS robustness on the cluster;
  - refuses to build if any outbreak listed in labels.csv is missing, rather than silently
    skipping it (the original's `if not os.path.exists: continue` would quietly shrink the
    dataset if an array task died).

★ THE `jhu` WINDOW (added 2026-07-29) is not just a third value of T.  HANDOFF §7's run recipe
already called `build_pt.sh jhu train`, but this script only knew p1/p2 and would have failed
three ways: KeyError on T_OF, a 2-field unpack of the 8-field JHU labels.csv, and — the
dangerous one — `x = gi[:, :T]` silently truncating away the burn-in.  For jhu:

  * x keeps ALL 42 columns.  Columns 0..20 are the pre-window burn-in and columns 21..41 the
    scored window; obs_layer needs the burn-in because reports landing inside the window come
    from infections before it (§5h: 74 of JHU's 249 reporting counties are exactly that class).
    The observation layer collapses (N, 42) -> (N, 21), so the GNN still sees 21 steps.
  * y is log r as usual, and the per-outbreak nuisances ride along on the Data object.  `alpha`
    is the one the loader must have: gen_dataset_jhu.py draws it log-U(0.05, 0.20) per outbreak
    and leaves it to be applied later, so a single global ALPHA in the loader would be wrong.
  * A_t_jhu is the 21-step SCORED-window mobility — byte-identical to A_t_p1 / the shipped
    A_t_1.pt.  It is written under its own name so a training run cannot silently pick up a
    56-step tensor.

Usage:  python build_pt.py p1 train
Env:    DATA_ROOT (for NMM_t_3142.hdf5), OUT_ROOT (where sim_out/ lives)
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
import gzip
import json
import time
import numpy as np
import torch
import h5py
from torch_geometric.data import Data

# Tx = columns kept on the Data object;  T_A = time steps of the adjacency the GNN runs over.
# They differ for jhu only, where the extra 21 columns are burn-in consumed by the observation
# layer and never fed to the encoder.
# `T_OF[w]` is the number of COLUMNS kept from each outbreak array (burn-in + window for the jhu
# designs, which store the burn-in so the observation layer can redraw the delay every epoch);
# `T_A_OF[w]` is the number of MOBILITY steps, i.e. the scored window itself.
#   jhu    B_MAX 21 + 21-day window = 42 columns, A_t has 21 steps
#   jhu56  B_MAX 21 + 56-day window = 77 columns, A_t has 56 steps   <- TWO_PHASE_PLAN §1.2
T_OF = {"p1": 21, "p2": 56, "jhu": 42, "jhu56": 77}
T_A_OF = {"p1": 21, "p2": 56, "jhu": 21, "jhu56": 56}
T0 = 0                                    # both windows start at column 0 of WM / real_inf

DEFAULT_DATA = (str(external_path('/insomnia001/depts/msph/users/qy2290/real_data_simulation'))
                if os.path.isdir(str(external_path('/insomnia001'))) else
                str(external_path('/Volumes/T7/Branching_data/real_simulation/training_seed3day_v2')))
DATA_ROOT = os.environ.get("DATA_ROOT", DEFAULT_DATA)
OUT_ROOT = os.environ.get("OUT_ROOT", os.path.join(os.getcwd(), "sim_out"))

# Fields carried from labels.csv onto the Data object (jhu only; p1/p2 label files are idx,r).
CARRY = ["alpha", "B", "M", "g", "kappa", "S", "seed_s", "post_kappa", "tau"]
# `tau` = the two-phase changepoint; `seed_s` and `post_kappa` are optional fields added for the
# Sen-GI import calibration and are carried only when labels.csv contains them.
DGP_CONTRACT = {
    "rt_timing": "instantaneous_child_infection_day_v1",
    "mobility_timing": "child_infection_day_v1",
    "dispersion_timing": "parent_cohort_day_v1",
}


def find_mobility():
    """NMM_t_3142.hdf5 lives beside the .pt tensors on the cluster but only in the source tree
    locally, so try DATA_ROOT first and fall back to the repo copy."""
    cands = [os.path.join(DATA_ROOT, "NMM_t_3142.hdf5"),
             os.path.join("codes", "real_simulation", "NMM_t_3142.hdf5")]
    for c in cands:
        if os.path.exists(c):
            return c
    sys.exit("ERROR: NMM_t_3142.hdf5 not found in " + " or ".join(cands))


def require_jhu_dgp_contract(outdir):
    """JHU arrays without this marker predate the offspring-day Rt/mobility correction."""
    marker = os.path.join(outdir, "dgp_contract.json")
    if not os.path.exists(marker):
        sys.exit(
            f"ERROR: {marker} is absent. Do not build a JHU dataset from unmarked arrays: they "
            "may use parent-day Rt/mobility. Regenerate into a new OUT_ROOT/JHU_WINDOW first.")
    with open(marker) as f:
        found = json.load(f)
    if found != DGP_CONTRACT:
        sys.exit(
            f"ERROR: DGP contract mismatch in {marker}:\n  found    {found}\n  required {DGP_CONTRACT}\n"
            "Regenerate both train and test sets with the current generator.")


def main():
    window, which = sys.argv[1], sys.argv[2]
    if window not in T_OF:
        sys.exit(f"ERROR: window must be one of {sorted(T_OF)}, got {window!r}")
    Tx, T_A = T_OF[window], T_A_OF[window]
    outdir = os.path.join(OUT_ROOT, f"{window}_{which}")
    labels = os.path.join(outdir, "labels.csv")

    # until the same day, so a jhu56 set generated before that fix sits in `jhu_train/` while this
    # looks in `jhu56_train/`.  The data is fine — only the directory name is old — so read it and
    # SAY SO, rather than sending someone back to regenerate 600 outbreaks.  Never silent: the
    # printed line is the only way to tell the two layouts apart afterwards.
    if not os.path.exists(labels) and window.startswith("jhu") and window != "jhu":
        alt = os.path.join(OUT_ROOT, f"jhu_{which}")
        if os.path.exists(os.path.join(alt, "labels.csv")):
            print(f"[{window}] NOTE: {outdir} is absent; reading {alt} instead — that set was "
                  f"generated before the window-tagged outdir fix. The .pt is written under the "
                  f"{window} name either way.", flush=True)
            outdir, labels = alt, os.path.join(alt, "labels.csv")
    if not os.path.exists(labels):
        gen = "gen_dataset_jhu.py" if window.startswith("jhu") else "gen_dataset.py"
        arg = which if window.startswith("jhu") else f"{window} {which}"
        sys.exit(f"ERROR: {labels} not found — run `{gen} {arg} --combine` first.\n"
                 f"       (generation writes $OUT_ROOT/$JHU_WINDOW_{which}; if the array ran "
                 f"without JHU_WINDOW={window} its outbreaks are in {OUT_ROOT}/jhu_{which}.)")
    if window.startswith("jhu"):
        require_jhu_dgp_contract(outdir)

    with open(labels) as f:
        rows = list(relocated_dict_reader(f))       # handles both the 2-field and the 8-field header
    if not rows:
        sys.exit(f"ERROR: {labels} has a header but no rows.")
    print(f"[{window}/{which}] {len(rows)} outbreaks listed in labels.csv "
          f"(fields: {', '.join(rows[0])})", flush=True)

    missing = [r["idx"] for r in rows
               if not os.path.exists(os.path.join(outdir, f"NewInf_{r['idx']}.npy.gz"))]
    if missing:
        sys.exit(f"ERROR: {len(missing)} outbreak file(s) missing, e.g. idx {missing[:8]}. "
                 f"Re-run the failed array tasks rather than building a short dataset.")

    carry = [c for c in CARRY if c in rows[0]]
    ds, t0 = [], time.time()
    for k, row in enumerate(rows):
        with gzip.open(os.path.join(outdir, f"NewInf_{row['idx']}.npy.gz"), "rb") as f:
            gi = np.load(f)
        if gi.shape[1] < T0 + Tx:
            sys.exit(f"ERROR: outbreak {row['idx']} has {gi.shape[1]} columns, need {T0 + Tx}. "
                     f"For jhu the generator must left-pad to B_MAX + 21 = 42.")
        x = torch.from_numpy(gi[:, T0:T0 + Tx].astype(np.float32, copy=False)).contiguous()
        # y is (1,) for the single-r design and (2,) = (log r_pre, log r_post) when the generator
        # ran two-phase.  Detected from labels.csv rather than from a flag, so a 1-d and a 2-d set
        # cannot be confused: the label file IS the record of which design produced the outbreaks.
        r_vals = [float(row["r"])] + ([float(row["r_post"])] if "r_post" in row else [])
        d = Data(x=x, y=torch.log(torch.tensor(r_vals, dtype=torch.float32)))
        for c in carry:                      # per-outbreak nuisances (jhu); alpha is required by the loader
            setattr(d, c, torch.tensor([float(row[c])], dtype=torch.float32))
        ds.append(d)
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{len(rows)}  ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(OUT_ROOT, exist_ok=True)
    a_path = os.path.join(OUT_ROOT, f"A_t_{window}.pt")
    # REUSE AN EXISTING TENSOR (2026-08-13).  The mobility networks are generated once and do not
    # change, and the assembled tensors already exist: A_t_jhu.pt (21 steps, 829 MB) and A_t.pt
    # (56 steps, 2.2 GB).  Without this, a jhu56 build would spend ~an hour re-reading the 5.5 GB
    # HDF5 to produce a byte-identical copy of a file that is already on disk, and store 2.2 GB
    # twice.  $A_T_PT points at it; the step count is CHECKED, because the 21-step tensor is not
    # reusable for a 56-day window and silently accepting it would train on the wrong graph.
    if not os.path.exists(a_path) and os.environ.get("A_T_PT"):
        src = os.environ["A_T_PT"]
        n_steps = torch.load(src, map_location="cpu", weights_only=False).shape[0]
        if n_steps < T_A:
            sys.exit(f"ERROR: A_T_PT={src} has {n_steps} steps but window {window} needs {T_A}. "
                     f"The 21-step A_t is NOT reusable for a longer window.")
        os.makedirs(OUT_ROOT, exist_ok=True)
        if n_steps == T_A:
            os.symlink(os.path.abspath(src), a_path)
            print(f"[{window}] A_t: symlinked {src} ({n_steps} steps) -> {a_path}", flush=True)
        else:
            A_t = torch.load(src, map_location="cpu", weights_only=False)[:T_A].contiguous()
            torch.save(A_t, a_path, _use_new_zipfile_serialization=False)
            print(f"[{window}] A_t: sliced first {T_A} of {n_steps} steps from {src}", flush=True)
    if not os.path.exists(a_path):
        with h5py.File(find_mobility(), "r") as f:
            A = f["WM"][T0:T0 + T_A]
        A_t = torch.from_numpy(A.astype(np.float32, copy=False)).contiguous()
        torch.save(A_t, a_path, _use_new_zipfile_serialization=False)
        print(f"[{window}] wrote {a_path}  {tuple(A_t.shape)}"
              + ("  (scored window only; the 21 burn-in columns of x are consumed by obs_layer)"
                 if window == "jhu" else ""), flush=True)

    out = os.path.join(OUT_ROOT, f"simulation_real_{window}_{which}.pt")
    tmp = out + ".tmp"
    torch.save(ds, tmp, _use_new_zipfile_serialization=False)
    os.replace(tmp, out)
    ys = torch.cat([d.y for d in ds]).exp()
    extra = ""
    if "alpha" in carry:
        al = torch.cat([d.alpha for d in ds])
        extra = f", alpha in [{al.min():.4f}, {al.max():.4f}]"
    print(f"[{window}/{which}] wrote {out}\n  {len(ds)} samples, x={tuple(ds[0].x.shape)}, "
          f"r in [{ys.min():.4g}, {ys.max():.4g}], {len(ys.unique())} distinct r{extra}", flush=True)


if __name__ == "__main__":
    main()
