"""Calibration diagnostics for Fig. S5 and the archived frozen WIS repeat.

Read-only evaluation: Gaussian log-r predictions and saved standard deviations.
No encoders, predictive means, scales, or perturbation distributions are fitted.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from collections import defaultdict
from statistics import NormalDist
import csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=PACKAGE_ROOT
OUT=(PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201')
LEVELS=np.r_[np.arange(.1,1,.1),.95,.99]
FIT_LEVELS=np.array([.25,.5,.75,.9,.95])
NORM=NormalDist();Z=np.array([NORM.inv_cdf((1+q)/2) for q in LEVELS]);Z95=NORM.inv_cdf(.975)
AXES=[('size','Seeding size'),('split','Seeding split'),('migrate','Mobility rate'),('migstruct','Mobility structure')]
SIGMAS=[0.,.1,.25,.5]
COLORS=['#7b8188','#65a7cd','#286bb0','#c44e22']
METHODS={'temperature':'Temperature','wis_global':'WIS constant','wis_adaptive':'WIS adaptive'}


def write_csv(name,rows):
 with ((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201')/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def wilson(k,n):
 p=k/n;z=Z95;den=1+z*z/n
 center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return center-half,center+half


def wis(y,mu,sd,levels=LEVELS):
 zz=np.array([NORM.inv_cdf((1+q)/2) for q in levels]);alpha=1-levels
 lo=mu[:,None]-sd[:,None]*zz;hi=mu[:,None]+sd[:,None]*zz
 penalty=hi-lo+2/alpha*(np.maximum(lo-y[:,None],0)+np.maximum(y[:,None]-hi,0))
 return (.5*abs(y-mu)+(alpha/2*penalty).sum(1))/(len(levels)+.5)


def evaluate(dataset,method,axis,sigma,r,arr):
 y,mu,sd=arr.T;n=len(y);err=y-mu
 covered=abs(err)[:,None]<=sd[:,None]*Z
 curves=[]
 for j,q in enumerate(LEVELS):
  k=int(covered[:,j].sum());lo,hi=wilson(k,n)
  curves.append(dict(dataset=dataset,method=method,axis=axis,sigma=sigma,r_true=r,n=n,
   nominal=float(q),covered=k,coverage=k/n,wilson95_lo=float(lo),wilson95_hi=float(hi),mean_log_width=float(np.mean(2*Z[j]*sd))))
 c95=next(x for x in curves if np.isclose(x['nominal'],.95))
 metric=dict(dataset=dataset,method=method,axis=axis,sigma=sigma,r_true=r,n=n,
  coverage95=c95['coverage'],coverage95_wilson_lo=c95['wilson95_lo'],coverage95_wilson_hi=c95['wilson95_hi'],
  mean_wis_common11=float(wis(y,mu,sd).mean()),mean_wis_historical5=float(wis(y,mu,sd,FIT_LEVELS).mean()),
  log_bias=float(np.mean(mu-y)),log_rmse=float(np.sqrt(np.mean(err**2))),
  mean_log_width95=float(np.mean(2*Z95*sd)),mean_width95=float(np.mean(np.exp(mu+Z95*sd)-np.exp(mu-Z95*sd))),
  mean_abs_coverage_error=float(np.mean(abs(covered.mean(0)-LEVELS))))
 return curves,metric


def save(fig,name):
 for ext in ('png','pdf'):fig.savefig((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201')/f'{name}.{ext}',dpi=180,facecolor='white',bbox_inches='tight')
 plt.close(fig)


def format_ax(ax):
 ax.plot([0,1],[0,1],color='.6',ls='--',lw=1,zorder=1)
 ax.set(xlim=(0,1),ylim=(0,1));ax.set_aspect('equal',adjustable='box')
 ax.spines[['top','right']].set_visible(False)
 ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=9)


def plot_pooled(curves,dataset,method,name,title):
 fig,axs=plt.subplots(1,4,figsize=(12.6,3.8),sharex=True,sharey=True)
 for ax,(axis,label) in zip(axs,AXES):
  format_ax(ax);ax.set_title(label,fontsize=12)
  for s,color in zip(SIGMAS,COLORS):
   a='baseline' if s==0 else axis
   rows=[x for x in curves if x['dataset']==dataset and x['method']==method and x['axis']==a and x['sigma']==s]
   rows=sorted(rows,key=lambda x:x['nominal'])
   x=np.array([v['nominal'] for v in rows]);y=np.array([v['coverage'] for v in rows])
   ax.plot(x,y,'o-',color=color,lw=1.6,ms=3,label=f'σ = {s:g}')
   ax.fill_between(x,[v['wilson95_lo'] for v in rows],[v['wilson95_hi'] for v in rows],color=color,alpha=.08,lw=0)
  ax.set_xlabel('Nominal central coverage',fontsize=10)
 axs[0].set_ylabel('Observed coverage',fontsize=10)
 handles=[Line2D([],[],color=c,marker='o',lw=1.6,ms=4,label=f'σ = {s:g}') for s,c in zip(SIGMAS,COLORS)]
 handles.append(Line2D([],[],color='.6',ls='--',label='Ideal coverage'))
 fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False,fontsize=10)
 fig.suptitle(title,fontsize=13,y=.995)
 fig.text(.5,.905,'Seven r values pooled equally; 1,400 outbreaks per curve · Ribbons: approximate 95% Wilson intervals',ha='center',fontsize=9)
 fig.subplots_adjust(left=.055,right=.99,top=.82,bottom=.25,wspace=.14)
 save(fig,name)


def plot_conditional(curves,dataset,method,name,title,rs,show_title=True):
 fig,axs=plt.subplots(4,7,figsize=(15.2,8.9),sharex=True,sharey=True)
 for i,(axis,label) in enumerate(AXES):
  for j,r in enumerate(rs):
   ax=axs[i,j];format_ax(ax)
   for s,c in zip(SIGMAS,COLORS):
    a='baseline' if s==0 else axis
    rows=sorted([x for x in curves if x['dataset']==dataset and x['method']==method and x['axis']==a and x['sigma']==s and x['r_true']==r],key=lambda x:x['nominal'])
    ax.plot([v['nominal'] for v in rows],[v['coverage'] for v in rows],color=c,lw=1.25)
   if i==0:ax.set_title(f'r = {r:g}',fontsize=11)
   if j==0:ax.set_ylabel(label+'\nObserved coverage',fontsize=9)
   if i==3:ax.set_xlabel('Nominal coverage',fontsize=9)
 fig.legend(handles=[Line2D([],[],color=c,lw=1.6,label=rf'$s$ = {s:g}') for s,c in zip(SIGMAS,COLORS)],loc='lower center',ncol=4,frameon=False)
 if show_title:fig.suptitle(title+' · 200 outbreaks per curve',fontsize=13,y=.99)
 fig.subplots_adjust(left=.07,right=.99,top=.94 if show_title else .97,bottom=.09,hspace=.28,wspace=.12)
 save(fig,name)


def main():
 audit=relocated_json_loads(((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201/source_validation.json')).read_text());assert audit['all_wis_sd_and_mean_predictions_replayed']
 groups=defaultdict(list);old=[];new=[]
 with Path(audit['sources']['current_figS5']['path']).open() as f:old=list(relocated_dict_reader(f))
 with Path(audit['sources']['wis_repeat']['path']).open() as f:new=list(relocated_dict_reader(f))
 for dataset,rows in [('current_figS5',old),('frozen_wis_repeat',new)]:
  for x in rows:
   axis=x['axis'];sig=float(x['sigma']);r=float(x['r_true']);mu=float(x['mu']);y=np.log(r)
   scales={'temperature':(np.log(float(x['hi']))-np.log(float(x['lo'])))/(2*Z95)} if dataset=='current_figS5' else {
    'temperature':float(x['sd_baseline']),'wis_global':float(x['sd_wis_global']),'wis_adaptive':float(x['sd_wis_adaptive'])}
   for method,sd in scales.items():groups[(dataset,method,axis,sig,r)].append([y,mu,sd])
 curves=[];metrics=[];pooled_curves=[];pooled_metrics=[];pools=defaultdict(list)
 for key,values in sorted(groups.items()):
  arr=np.asarray(values);cc,mm=evaluate(*key,arr);curves+=cc;metrics.append(mm)
  pools[key[:-1]].append(arr)
 for key,arrays in sorted(pools.items()):
  arr=np.concatenate(arrays);cc,mm=evaluate(*key,'all',arr);pooled_curves+=cc;pooled_metrics.append(mm)
  cells=[m for m in metrics if (m['dataset'],m['method'],m['axis'],m['sigma'])==key]
  mm['minimum_cell_coverage95']=min(x['coverage95'] for x in cells)
  mm['maximum_cell_coverage95']=max(x['coverage95'] for x in cells)
 write_csv('coverage_by_condition.csv',curves);write_csv('metrics_by_condition.csv',metrics)
 write_csv('coverage_by_axis_sigma.csv',pooled_curves);write_csv('metrics_by_axis_sigma.csv',pooled_metrics)
 # Original 95% figure points must be recovered exactly from the full distribution.
 for m in metrics:
  if m['dataset']=='current_figS5':
   source=[x for x in old if x['axis']==m['axis'] and float(x['sigma'])==m['sigma'] and float(x['r_true'])==m['r_true']]
   assert abs(np.mean([int(x['cover']) for x in source])-m['coverage95'])<1e-14
 comparisons=[];rng=np.random.default_rng(20261201)
 for axis,sig in sorted({(x['axis'],float(x['sigma'])) for x in new}):
  for method in ('wis_global','wis_adaptive'):
   deltas=[];boot=np.zeros(500);ntotal=0
   for r in sorted({float(x['r_true']) for x in new}):
    a=np.asarray(groups[('frozen_wis_repeat','temperature',axis,sig,r)])
    b=np.asarray(groups[('frozen_wis_repeat',method,axis,sig,r)])
    np.testing.assert_array_equal(a[:,:2],b[:,:2])
    d=wis(*b.T)-wis(*a.T);deltas.extend(d);ntotal+=len(d)
    boot+=d[rng.integers(0,len(d),size=(500,len(d)))].sum(1)
   boot/=ntotal
   comparisons.append(dict(axis=axis,sigma=sig,method=method,n=ntotal,paired_wis_difference=float(np.mean(deltas)),
    stratified_bootstrap95_lo=float(np.quantile(boot,.025)),stratified_bootstrap95_hi=float(np.quantile(boot,.975)),means_unchanged=True))
 write_csv('paired_wis_comparison.csv',comparisons)
 rs=sorted({float(x['r_true']) for x in old})
 plot_pooled(pooled_curves,'current_figS5','temperature','figS5_calibration_original_temperature','Calibration report for the current Fig. S5: temperature')
 plot_pooled(pooled_curves,'frozen_wis_repeat','wis_adaptive','figS5_calibration_frozen_WIS','Calibration under misspecification: frozen WIS repeat')
 plot_conditional(curves,'current_figS5','temperature','figS5_calibration_temperature_by_r','Current Fig. S5: temperature calibration',rs)
 plot_conditional(curves,'frozen_wis_repeat','wis_adaptive','figS5_calibration_WIS_by_r','Frozen WIS repeat: conditional calibration',rs,show_title=False)
 lines=['# Fig. S5 calibration report','',
  'This report evaluates uncertainty under misspecified seeding size, seeding split, mobility rate and mobility structure. It reports full nominal-versus-observed coverage curves in addition to the existing 95% coverage figure. No fitting or model selection was performed on the perturbation test outbreaks.','',
  '## Source identity and evaluation design','',
  '- **Current Fig. S5:** the original 18,200 temperature-calibrated predictions, identical in the frozen baseline and the original sensitivity folder. There are 91 conditions, with 200 outbreaks per condition: seven r values × (one unperturbed baseline + four perturbation axes × three nonzero sigma values).',
  '- **Frozen WIS repeat:** a separate 18,200-outbreak evaluation of the same original Fig5a encoder family. It includes 16,800 newly generated perturbed outbreaks and 1,400 unperturbed baseline outbreaks reused from that WIS experiment’s earlier test pass. Temperature, constant WIS and adaptive WIS are compared on identical outbreaks and predictive means within this repeat.',
  '- The baseline sigma=0 curve is displayed in each axis panel for reference; its outbreaks are counted once in each dataset, not four times.',
  '- The archived WIS scales were fitted on unperturbed grid seeds 270–284 and validated on 285–299, with 315 outbreaks in each partition across 21 r values. Encoder/BLR fitting used seeds <240, and checkpoint selection used 240–269. Temperature used the original 240–299 holdout, overlapping its checkpoint-selection data. This original temperature protocol is disclosed rather than described as independent calibration.',
  '- Archived WIS fitting used nominal levels 25%, 50%, 75%, 90% and 95%. This report evaluates every method on common levels 10%, 20%, …, 90%, 95% and 99%, and provides WIS under both the common eleven-level and historical five-level definitions. This is evaluation only; saved scales are unchanged.',
  '- The encoder graph remains unperturbed during mobility misspecification. The perturbation affects the outbreak-generating mobility. No retraining or scenario-specific recalibration is performed.','',
  '## Pooled results by perturbation','',
  'Pooled coverage averages seven equally represented r strata. Read the per-r tables and figures alongside it; pooling can conceal undercoverage. Widths and WIS below are on the log-r scale. Wilson intervals quantify Monte Carlo uncertainty and are not posterior intervals for r.','',
  '| Evaluation | Method | Axis | Sigma | N | 95% coverage | Range across r | Mean log width | Mean WIS (11 levels) |',
  '|---|---|---|---:|---:|---:|---:|---:|---:|']
 for m in pooled_metrics:
  lines.append(f"| {m['dataset']} | {METHODS[m['method']]} | {m['axis']} | {m['sigma']:g} | {m['n']} | {m['coverage95']:.2%} | {m['minimum_cell_coverage95']:.1%}–{m['maximum_cell_coverage95']:.1%} | {m['mean_log_width95']:.3f} | {m['mean_wis_common11']:.4f} |")
 lines+=['','## Conditional findings','']
 findings={}
 for dataset,method,label in [('current_figS5','temperature','Current Fig. S5 (temperature)'),('frozen_wis_repeat','wis_adaptive','Frozen WIS repeat (adaptive)')]:
  sub=[m for m in metrics if m['dataset']==dataset and m['method']==method]
  worst=min(sub,key=lambda x:x['coverage95']);below=[m for m in sub if m['coverage95']<.95]
  findings[dataset]=dict(worst=worst,cells_below_nominal=len(below),n_cells=len(sub))
  lines.append(f"- **{label}:** 95% coverage ranges from {min(x['coverage95'] for x in sub):.1%} to {max(x['coverage95'] for x in sub):.1%}. The lowest cell is {worst['axis']}, sigma={worst['sigma']:g}, r={worst['r_true']:g}: {worst['coverage95']:.1%} (Wilson 95% interval {worst['coverage95_wilson_lo']:.1%}–{worst['coverage95_wilson_hi']:.1%}; n=200). {len(below)} of 91 cells have point coverage below 95%; a point estimate below nominal alone is not a significance test.")
 lines+=['',
  'The WIS repeat must not inherit the old temperature-only claim that coverage remains near 95% in every condition. Lower WIS and narrower intervals do not guarantee nominal coverage. These results assess robustness under specified perturbation distributions, not arbitrary model misspecification.',
  '', '## Provenance limits and later model revisions','',
  'The source audit confirms that all seven WIS-repeat encoders match the frozen original Fig5a checkpoints, reconstructs the original Bayesian head from cached training features solely for verification, then replays every saved repeat mean, variance and WIS standard deviation using the frozen scales, and checks all 14 scale-checkpoint hashes. Test seed sets are disjoint from the original Fig. S5. No original predictions or manuscript files were replaced.',
  '', 'Later November Fig5a rebuilds for r=0.025 and r=2.0 have different encoder hashes (see source_validation.json). This historical sensitivity report is not a sensitivity validation of those rebuilt predictors. If they are selected for the revised main Fig5a, their sensitivity predictions and calibration report need a matching evaluation. The archived WIS five-level, single-validation-split design also differs from the newer eleven-level cross-validation protocol; this report does not relabel it.',
  '', '## Files','',
  '- `figS5_WIS_log_ratio_violin_s.png/.pdf`: latest requested version, showing individual natural-log spans ln(U95/L95) as violins. Perturbation strength is labelled s, with equally spaced categories 0, 0.1, 0.25, 0.5 coloured grey, light blue, blue and orange. Seven r rows, four misspecification columns, all 200 observations per violin retained. Reproduce with `code/plot_violin_interval_widths.py --log-ratio`; see `violin_log_ratio_s_validation.json`.',
  '- `figS5_WIS_widths_violin_linear.png/.pdf`: latest requested width distribution figure. Each sigma has a violin of 200 original-scale widths U95-L95 on a zero-based linear y-axis; seven r rows and four misspecification columns. Faint dots retain individual widths and thin bars mark medians. Full ranges including outliers are retained, with axes shared within each r row. Reproduce with `code/plot_violin_interval_widths.py`; checks and hashes are in `violin_widths_linear_validation.json`.',
  '- `figS5_WIS_intervals_coloured_bounds.png/.pdf`: latest styling: upper-bound curves orange (alpha 0.05), lower-bound curves blue (alpha 0.05), and light-grey fills between each lower/upper pair (alpha 0.008). Same 200 intervals per condition, ranks and continuous display interpolation as above; no new calibration. Reproduce with `code/plot_individual_intervals.py --bounds-colours`; see `coloured_bounds_validation.json`.',
  '- `figS5_WIS_intervals_continuous.png/.pdf`: latest one-colour continuous-fill version. All 200 interval pairs at each sigma are retained, sorted independently by interval centre, and their ranks connected for visual interpolation. Darkness shows overlapping intervals. Connections are not paired outbreak trajectories or evaluations at intermediate sigma. Reproduce with `code/plot_individual_intervals.py --continuous`; see `continuous_intervals_validation.json`.',
  '- `figS5_WIS_intervals_all_outbreaks.png/.pdf`: latest requested interval display. Each of 200 outbreaks contributes a transparent fill from L95 to U95 at its sigma; darker regions indicate more overlapping intervals. Rows are true r, columns are misspecification, and y shows r on a logarithmic scale. Dashed lines mark true r. This displays full intervals, not U95-L95 widths. Reproduce with `code/plot_individual_intervals.py`; endpoint/source checks are in `individual_intervals_validation.json`.',
  '- `figS5_calibration_original_temperature.png/.pdf`: pooled nominal/observed curves for the exact current Fig. S5 data.',
  '- `figS5_calibration_frozen_WIS.png/.pdf`: pooled nominal/observed curves for the separate frozen adaptive-WIS repeat.',
  '- `figS5_calibration_temperature_by_r.png/.pdf` and `figS5_calibration_WIS_by_r.png/.pdf`: 28-panel conditional curves, with 200 outbreaks behind each curve.',
  '- `coverage_by_condition.csv`: all nominal levels, coverage counts and Wilson intervals for each true-r condition.',
  '- `metrics_by_condition.csv`: 95% coverage, interval widths, WIS, log bias and RMSE for each condition.',
  '- `figS5_interval_widths_WIS.png/.pdf`: four-panel median 95% interval log-span, log10(U95/L95), versus true r; no overall title, error bars or uncertainty bands. Uses the same archived adaptive-WIS predictions as the conditional calibration figure.',
  '- `interval_widths_WIS_by_condition.csv`: 91 conditions with median log-spans, absolute widths, multiplicative spans, coverage and changes in median log-width relative to the unperturbed baseline. `interval_widths_validation.json` records source checks and artifact hashes. Reproduce with `code/plot_interval_widths.py`.',
  '- `figS5_interval_widths_WIS_all_outbreaks.png/.pdf`: requested individual-width figure; seven true-r rows and four misspecification columns, sigma on x, original-scale U95-L95 on a logarithmic y-axis shared within each row. Every condition shows all 200 outbreaks with transparent dots and small horizontal jitter; no median, error bars, overall title or interval-ratio transformation. The unperturbed baseline is repeated in all four columns.',
  '- `interval_widths_WIS_all_outbreaks.csv`: 18,200 unique outbreaks with interval endpoints and individual original-scale widths. `individual_interval_widths_validation.json` verifies source identity, all 91 mean/median widths, and 22,400 displayed dots including repeated baselines. Reproduce with `code/plot_individual_interval_widths.py`.',
  '- `coverage_by_axis_sigma.csv` and `metrics_by_axis_sigma.csv`: correctly pooled summaries.',
  '- `paired_wis_comparison.csv`: paired WIS differences within the repeat with 500-replicate stratified bootstrap intervals; no cross-dataset pairing.',
  '- `source_validation.json`: source hashes and frozen-prediction replay checks.','']
 ((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201/REPORT.md')).write_text('\n'.join(lines))
 summary=dict(report_role='evaluation_only_no_refitting',n_original=18200,n_repeat=18200,n_conditions_per_dataset=91,
  levels=LEVELS.tolist(),findings=findings,original_95_coverage_reproduced=True,paired_means_unchanged=True,
  sources=audit['sources'],limitation='Archived sensitivity predictor family; later Fig5a rebuilds require their own matching sensitivity evaluation.')
 ((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201/summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
 # Cross-check report export sizes and recorded 95% counts.
 assert len(metrics)==364 and len(curves)==4004 and len(pooled_metrics)==52 and len(pooled_curves)==572
 files=[p for p in (PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201').iterdir() if p.suffix in ('.csv','.png','.pdf','.md','.json') and p.name!='report_validation.json']
 ((PACKAGE_ROOT / 'data/sensitivity/figS5_calibration_20261201/report_validation.json')).write_text(json.dumps(dict(n_condition_metrics=364,n_condition_curve_rows=4004,n_pooled_metrics=52,n_pooled_curve_rows=572,
  original95_reproduced=True,counts_correct=True,no_recalibration=True,
  sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
 print(json.dumps(findings,indent=2))


if __name__=='__main__':main()
