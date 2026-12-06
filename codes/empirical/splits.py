"""
splits.py — train/val/test partitioning for the real-data rebuild.

⚠ WHY THIS FILE EXISTS (bug found 2026-07-29, before any cluster time was spent).

`train_tv_det.py::split_by_seed` and `infer_real_tv.py::split_fit_hold` both recover a
"realisation seed" as the running count of each rounded log-r label, then split by seed rank
*within* the label.  That is correct for the SHIPPED design (21-point r grid x 300 replicates)
but silently wrong for the design `training_rebuild/README.md` §1 adopted — continuous
log-uniform r, one realisation each.  With every label distinct, counts[v] == 1, so

    s = 0  <  train_frac * 1 = 0.8   ->   EVERY sample lands in train.

Measured on the exact draw `gen_dataset.py` makes (6,300 log-uniform on [0.025, 20]):

    train 6300 | val 0 | test 0          (grid design, for contrast: 5040 | 630 | 630)

The failure is silent and it destroys the run:
  * `eval_mse` returns `se / max(1, n)` = **0.0** for an empty index set;
  * so val MSE is 0.0 at every epoch, `best_vm` locks to 0.0 at epoch 0, and `vm < best_vm`
    is never true again;
  * the checkpoint written is therefore the **epoch-0, untrained** model, and training
    early-stops at epoch 25 having saved nothing else;
  * downstream, `split_fit_hold` returns an empty `hold`, so the Laplace temperature
    calibration takes `np.quantile` / `np.polyfit` of an empty array.

Both call sites now route through `auto_split` here.

Two regimes, detected from the label replication factor:

  REPLICATED (r grid x G realisations) -> `split_by_seed`, unchanged, leakage-free by seed.
  CONTINUOUS (log-uniform r)           -> `stratified_split`: rank the outbreaks by log r and
      deal 8/1/1 within each consecutive block of 10, with the position inside the block
      permuted.  Every fold then spans the full r range with the same density, which a plain
      random split only achieves in expectation — and val is small (10%), so that matters.
      Leakage is not a concern here: each outbreak has its own r AND its own seed.
"""
import numpy as np

FRACS = (0.8, 0.1, 0.1)


def replication_factor(ylog, round_dec=4):
    """samples per distinct label; ~G for a replicated grid, ~1.0 for continuous draws."""
    return len(ylog) / max(1, len(np.unique(np.round(np.asarray(ylog), round_dec))))


def split_by_seed(ylog, train_frac=0.8, val_frac=0.1, round_dec=4):
    """Replicated-grid split: by realisation seed WITHIN each dispersion label.

    Unchanged from train_tv_det.py — kept for the fixed-r TEST grids and for reproducing any
    result produced on the shipped 21x300 design.
    """
    lab = np.round(np.asarray(ylog), round_dec)
    counts = {}
    for v in lab:
        counts[v] = counts.get(v, 0) + 1
    running, tr, va, te = {}, [], [], []
    for i, v in enumerate(lab):
        s = running.get(v, 0)
        running[v] = s + 1
        c = counts[v]
        if s < train_frac * c:
            tr.append(i)
        elif s < (train_frac + val_frac) * c:
            va.append(i)
        else:
            te.append(i)
    return np.array(tr, dtype=int), np.array(va, dtype=int), np.array(te, dtype=int)


def stratified_split(ylog, fracs=FRACS, seed=0, block=10):
    """Continuous-r split, stratified on log r so every fold spans the full range."""
    ylog = np.asarray(ylog, dtype=float)
    n_va = int(round(fracs[1] * block))
    n_te = int(round(fracs[2] * block))
    n_tr = block - n_va - n_te
    if n_tr < 1 or n_va < 1 or n_te < 1:
        raise ValueError(f"fracs={fracs} with block={block} gives a degenerate deal "
                         f"({n_tr}/{n_va}/{n_te}); raise `block`")
    pattern = np.array([0] * n_tr + [1] * n_va + [2] * n_te)

    rng = np.random.default_rng(seed)
    order = np.argsort(ylog, kind="stable")          # rank by dispersion
    fold = np.empty(len(ylog), dtype=int)
    for b in range(0, len(order), block):
        blk = order[b:b + block]
        fold[blk] = rng.permutation(pattern)[:len(blk)]
    return (np.where(fold == 0)[0], np.where(fold == 1)[0], np.where(fold == 2)[0])


def auto_split(ylog, fracs=FRACS, seed=0, round_dec=4, verbose=True, tag=""):
    """Dispatch on the design actually present in `ylog`, and say which was used.

    Silence is what made the original bug expensive, so this always announces the regime and
    the resulting fold sizes, and refuses to return an empty val or test fold.
    """
    rep = replication_factor(ylog, round_dec)
    if rep >= 2.0:
        tr, va, te = split_by_seed(ylog, fracs[0], fracs[1], round_dec)
        how = f"split-by-seed (replicated grid, {rep:.0f} realisations/label)"
    else:
        tr, va, te = stratified_split(ylog, fracs, seed)
        how = f"stratified-by-log-r (continuous, {rep:.2f} samples/distinct label)"
    if verbose:
        pre = f"[{tag}] " if tag else ""
        print(f"{pre}split: {how} -> train {len(tr)} | val {len(va)} | test {len(te)}", flush=True)
    if len(va) == 0 or len(te) == 0:
        raise ValueError(f"degenerate split ({len(tr)}/{len(va)}/{len(te)}) from {len(ylog)} "
                         f"samples — this is the failure mode splits.py exists to prevent")
    return tr, va, te


def auto_fit_hold(ylog, train_frac=0.8, seed=0, round_dec=4, verbose=True, tag=""):
    """Two-way version for the post-hoc Laplace: fit = the encoder's training fold,
    hold = val+test (never seen by the encoder), so temperature/affine recalibration is
    leakage-free."""
    tr, va, te = auto_split(ylog, (train_frac, (1 - train_frac) / 2, (1 - train_frac) / 2),
                            seed, round_dec, verbose, tag)
    return tr, np.sort(np.concatenate([va, te]))


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    cont = np.log(np.exp(rng.uniform(np.log(0.025), np.log(20.0), 6300)))
    grid = np.log(np.repeat(np.geomspace(0.025, 20, 21), 300))

    print("continuous log-uniform r (gen_dataset*.py TRAIN):")
    print("  OLD split_by_seed      ->", [len(a) for a in split_by_seed(cont)])
    tr, va, te = auto_split(cont, tag="cont")
    for nm, ix in (("train", tr), ("val", va), ("test", te)):
        r = np.exp(cont[ix])
        print(f"    {nm:5s} n={len(ix):5d}  r in [{r.min():.4f}, {r.max():.3f}]  "
              f"median {np.median(r):.3f}")
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(cont)

    print("\nreplicated grid (shipped design) — must be unchanged:")
    print("  OLD split_by_seed      ->", [len(a) for a in split_by_seed(grid)])
    print("  NEW auto_split         ->", [len(a) for a in auto_split(grid, verbose=False)])
    assert all(np.array_equal(a, b) for a, b in zip(split_by_seed(grid), auto_split(grid, verbose=False)))
    print("\nOK — continuous fixed, replicated path bit-identical.")
