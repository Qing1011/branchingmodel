#!/usr/bin/env python3
"""
sa_eval.py — aggregate SA replicate CSVs -> per-cell metrics + SI figure (new-model SA).

Metrics per (axis, sigma, r) cell, all on the log scale, bias/coverage on the MEDIAN
estimate (invariant to the Item-3 CI inflation):
  log_bias  = mean(log r_hat - log r)          (primary bias; ~0 = unbiased)
  rel_bias  = mean(r_hat / r) - 1              (multiplicative)
  ciw_log   = mean(log hi - log lo)            (interval width in log space)
  cov95     = mean(lo <= r <= hi)              (target 0.95)

Figure: 3 metric rows (bias / CI-width / coverage) x N axis columns, x=sigma, one line
per true-r, 0.95 coverage guide. Baseline (sigma=0) is prepended to every axis as the anchor.

Usage:  python sa_eval.py --csv results_seed.csv results_mig.csv --out fig_item1_sa.png
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AXIS_LABEL = {"size": "Seeding size (P3)", "split": "Seeding split (P4)",
              "migrate": "Migration rate (P1)", "migstruct": "Migration structure (P2)"}
AXIS_ORDER = ["size", "split", "migrate", "migstruct"]


def load(csvs):
    rows = []
    for c in csvs:
        with open(c) as f:
            rows += list(relocated_dict_reader(f))
    for x in rows:
        for k in ("sigma", "r_true", "r_hat", "lo", "hi"):
            x[k] = float(x[k])
        x["cover"] = int(x["cover"])
    return rows


def cell_metrics(sub):
    r = np.array([x["r_true"] for x in sub]); rh = np.array([x["r_hat"] for x in sub])
    lo = np.array([x["lo"] for x in sub]); hi = np.array([x["hi"] for x in sub])
    cov = np.array([x["cover"] for x in sub])
    return dict(n=len(sub),
                log_bias=float(np.mean(np.log(rh) - np.log(r))),
                rel_bias=float(np.mean(rh / r) - 1),
                ciw_log=float(np.mean(np.log(hi) - np.log(lo))),
                cov95=float(np.mean(cov)),
                cov_se=float(np.sqrt(np.mean(cov) * (1 - np.mean(cov)) / max(len(sub), 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="fig_item1_sa.png")
    ap.add_argument("--table", default="sa_metrics.csv")
    args = ap.parse_args()
    rows = load(args.csv)

    axes_present = [a for a in AXIS_ORDER if any(x["axis"] == a for x in rows)]
    rs = sorted(set(x["r_true"] for x in rows))
    base = [x for x in rows if x["axis"] == "baseline"]


    trows = []
    for a in ["baseline"] + axes_present:
        for sig in sorted(set(x["sigma"] for x in rows if x["axis"] == a)):
            for r in rs:
                sub = [x for x in rows if x["axis"] == a and x["sigma"] == sig and x["r_true"] == r]
                if sub:
                    m = cell_metrics(sub); m.update(axis=a, sigma=sig, r_true=r); trows.append(m)
    with open(args.table, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["axis", "sigma", "r_true", "n", "log_bias",
                                           "rel_bias", "ciw_log", "cov95", "cov_se"])
        wr.writeheader()
        for m in trows:
            wr.writerow({k: m[k] for k in wr.fieldnames})
    print(f"wrote {args.table} ({len(trows)} cells)")


    metrics = [("log_bias", "log bias", 0.0), ("ciw_log", "CI width (log)", None),
               ("cov95", "coverage", 0.95)]
    nA = len(axes_present)
    fig, axs = plt.subplots(3, nA, figsize=(3.4 * nA, 8.4), squeeze=False, sharex=True)
    cmap = plt.cm.viridis(np.linspace(0, 0.92, len(rs)))
    for ci, a in enumerate(axes_present):
        sigs = sorted(set(x["sigma"] for x in rows if x["axis"] == a))
        sig_axis = [0.0] + sigs                                      # prepend baseline anchor
        for mi, (key, ylab, guide) in enumerate(metrics):
            ax = axs[mi][ci]
            for k, r in enumerate(rs):
                ys = []
                for sig in sig_axis:
                    src = base if sig == 0.0 else rows
                    sub = [x for x in src if x["axis"] == ("baseline" if sig == 0.0 else a)
                           and x["sigma"] == sig and x["r_true"] == r]
                    ys.append(cell_metrics(sub)[key] if sub else np.nan)
                ax.plot(sig_axis, ys, "-o", ms=4, color=cmap[k], label=f"r={r:g}")
            if guide is not None:
                ax.axhline(guide, ls="--", lw=1, color="grey")
            if mi == 0:
                ax.set_title(AXIS_LABEL[a], fontsize=11)
            if ci == 0:
                ax.set_ylabel(ylab)
            if mi == 2:
                ax.set_xlabel("σ (log-normal mis-specification)"); ax.set_ylim(0, 1.03)
    axs[0][-1].legend(fontsize=7, ncol=2, loc="best")
    fig.suptitle("Item 1 — sensitivity of the BLL-GNN r-estimate (clean-build model)\n"
                 "true infections, Fig-5a scope; bias/coverage on the median", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
