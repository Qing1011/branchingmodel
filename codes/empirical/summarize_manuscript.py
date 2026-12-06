#!/usr/bin/env python3
"""Summarize the completed empirical WIS run and its independent-test diagnostics."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=PACKAGE_ROOT
sys.path.insert(0,str((PACKAGE_ROOT / 'codes/empirical')))
import joint_wis as W


def level95(metrics):
    return next(x for x in metrics["levels"] if np.isclose(x["nominal"],.95))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    check=relocated_json_loads((run/"manuscript_predictor_check.json").read_text())
    assert check["passed"]
    allocation=relocated_json_loads((run/"allocation.json").read_text())
    test=relocated_json_loads((run/"evaluation/empirical_wis_test_independent_test.json").read_text())
    real=relocated_json_loads((run/"real/empirical_wis_real.json").read_text())
    cal=W.load_calibrator(run/"calibrator.json")
    labels=("Pre-lockdown r","Post-lockdown r","Post/pre ratio")
    rows=[]
    conditional={}
    for key,label in zip(W.NAMES,labels):
        t=test["temperature"]["overall"][key];w=test["wis"]["overall"][key]
        rows.append(dict(parameter=label,temperature_wis=t["wis"],wis_calibrated_wis=w["wis"],
            relative_reduction_percent=100*(1-w["wis"]/t["wis"]),
            temperature95=level95(t),wis95=level95(w)))
    for key in W.NAMES[:2]:
        conditional[key]=[dict(true_r=float(np.exp(r["true_log_value"])),
            n=r["metrics"][key]["n"],coverage95=level95(r["metrics"][key])["coverage"])
            for r in test["wis"]["by_parameter"][key]]
    out=dict(independent_test_n=test["n_test"],means_unchanged=test["means_unchanged"],
             selected_calibrator=cal["selected"],cv={k:v["mean_objective"] for k,v in cal["cv"].items()},
             manuscript_predictor_check=check,summary=rows,conditional95=conditional,real=real["real"],sources=cal["provenance"]["sources"],
             calibrated_probabilities=dict(temperature=test["temperature"]["probability"],
                                           wis=test["wis"]["probability"]))
    W.write_json(run/"summary.json",out)
    text=["# Manuscript-model WIS calibration — 1 December 2026", "",
          "The manuscript headline encoder (cluster job 12570262, symmetric log-uniform priors [0.025, 20]) and reconstructed Bayesian head were frozen on the Mac GPU. "
          "The source simulator exactly reproduced three archived training outbreaks. "
          "Calibration used 2,000 newly simulated outbreaks; testing used another 2,000 "
          "outbreaks with independent seeds. Both methods use identical predictive means.", "",
          f"Selected residual-scale model: **{cal['selected']}**. "
          "Selection used five-fold grouped CV and equally weighted log-pre/log-post/log-ratio WIS.", "",
          "| Quantity | Temperature WIS | Calibrated WIS | Reduction | Temperature 95% coverage | WIS 95% coverage |",
          "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        text.append(f"| {row['parameter']} | {row['temperature_wis']:.4f} | {row['wis_calibrated_wis']:.4f} | "
                    f"{row['relative_reduction_percent']:.1f}% | {row['temperature95']['coverage']:.3f} | "
                    f"{row['wis95']['coverage']:.3f} |")
    text += ["", "Scores and interval widths are evaluated on logarithmic scales. "
             "Pooled coverage does not establish calibration in every parameter/grid group. "
             "The independent-test JSON contains conditional results, sample sizes and Wilson intervals.", ""]
    boundary=[max(conditional[key],key=lambda r:r["true_r"]) for key in W.NAMES[:2]]
    text += [f"At the highest tested dispersion (r = {boundary[0]['true_r']:.3g}), "
             f"95% WIS coverage is {boundary[0]['coverage95']:.1%} for pre-lockdown "
             f"and {boundary[1]['coverage95']:.1%} for post-lockdown dispersion "
             "(200 test outbreaks per parameter value). See conditional results for all tested parameter values.", "",
             "## Real record", "", "| Quantity | Median | WIS central 95% interval |", "|---|---:|---:|"]
    for key,label in zip(("r_pre","r_post","ratio"),labels):
        item=real["real"][key]
        text.append(f"| {label} | {item['median']:.5g} | {item['ci'][0]:.5g}–{item['ci'][1]:.5g} |")
    r=real["real"]
    text += ["", f"P(r_post > r_pre) = {r['p_post_gt_pre']:.4f}; prior reference = "
             f"{r['p_post_gt_pre_prior']:.4f}. Recorded real-record leverage ratio = **{r['ood_ratio']:.2f}**.", ""]
    if r["ood_ratio"]>10:
        text += ["The real record exceeds the existing OOD threshold. Simulation calibration does "
                 "not resolve that simulator/observable mismatch; these real-data estimates "
                 "must not be treated as validated biological conclusions.", ""]
    text += ["## Reproduction and provenance", "",
             "The 6,300 historical outbreaks supplied 5,040 fitting and 1,260 historical "
             "mean-correction/temperature observations. Fresh WIS calibration and test ensembles "
             "are disjoint from those data. The 10 × 10 joint grid has 20 realizations per cell "
             "in each new ensemble. Calibration seeds start at 300,000,000; test seeds at 400,000,000.", "",
             "Reporting-noise seeds are independent as well: 20,261,201 for calibration "
             "and 20,261,202 for testing, recorded before test prediction in "
             "`observation_seed_allocation.json`.", "",
             "This is an MPS/bfloat16 reconstruction of the original GPU-trained predictor; "
             "historical CUDA/bfloat16 summaries differ as quantified below. The frozen predictor "
             "is identical for the temperature and WIS comparison in this run.", "",
             "Artifacts: `head/frozen_head.json`, `calibrator.json`, `simulation_manifest.json`, "
             "`simulator_replay_pilot.json`, `evaluation/empirical_wis_test_independent_test.json`, "
             "`real/empirical_wis_real.json`, and `summary.json`.", ""]
    text += ["## Agreement with the manuscript predictor", "",
             "The original CUDA/bfloat16 Bayesian-head arrays were not found locally. The local head was "
             "reconstructed from the correct checkpoint and original training ensemble, without "
             "adjusting any parameter to match the real record. This precision/platform difference "
             "is separate from WIS calibration. WIS preserves the local frozen medians exactly.", "",
             "| Quantity | Archived manuscript median | Local frozen median | Difference |",
             "|---|---:|---:|---:|"]
    for label,original,new,delta in zip(labels[:2],check["original_medians"],check["reconstructed_medians"],check["relative_difference"]):
        text.append(f"| {label} | {original:.8g} | {new:.8g} | {delta:+.2%} |")
    text += ["", "Raw WIS intervals are shown without clipping to the training range. "
             "Manuscript-model results supersede the older-checkpoint diagnostic in run_20261201; "
             "the original manuscript and frozen baseline files were not edited.", ""]
    W.write_new(run/"RESULTS.md","\n".join(text).encode())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(9,3),sharex=True,sharey=True,layout="constrained")
    for ax,key,label in zip(axes,W.NAMES,labels):
        ax.plot([0,1],[0,1],color=".75",lw=1)
        for method,color,style,name in (("temperature",".45","--","Temperature"),("wis","#2866a8","-","WIS")):
            data=test[method]["overall"][key]["levels"]
            ax.plot([x["nominal"] for x in data],[x["coverage"] for x in data],style,
                    color=color,lw=1.8,label=name)
        ax.set(title=label,xlabel="Nominal central coverage",xlim=(0,1),ylim=(0,1))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Independent-test coverage")
    axes[-1].legend(frameon=False,loc="lower right")
    fig.savefig(run/"independent_test_coverage.png",dpi=180)
    fig.savefig(run/"independent_test_coverage.pdf")
    plt.close(fig)
    print(json.dumps(dict(selected=cal["selected"],summary=rows),indent=2))


if __name__=="__main__":
    main()
