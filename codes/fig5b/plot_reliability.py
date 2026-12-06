"""Nominal versus empirical interval coverage for the seven fixed encoders."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from statistics import NormalDist
import csv
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

RUN = (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')
CONTEXTS = ['0.025', '0.06', '0.1', '0.3', '0.6', '1.0', '2.0']
LEVELS = np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
Z = np.array([NormalDist().inv_cdf((1+x)/2) for x in LEVELS])


def load(path):
    with np.load(path) as f:
        return {k:f[k] for k in f.files}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    frozen=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_freeze.json')).read_text())
    assert all(sha((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/k)==v for k,v in frozen['files'].items())
    panels=[]
    pooled_error=[]
    pooled_scales={k:[] for k in ('temperature60','wis_oof')}
    for r in CONTEXTS:
        d=load((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/calibration_r-{r}.npz')
        head=load((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/fixed_predictor_r-{r}.npz')
        scales=load((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/calibration_scales_r-{r}.npz')
        error=abs(d['y']-d['mu'])
        sd={'temperature60':float(head['original_temperature'])*np.sqrt(d['variance']),
            'wis_oof':scales['sd_oof_selected']}
        assert len(error)==2520
        for s in sd.values():assert np.all(np.isfinite(s)) and np.all(s>0)
        panels.append((r,error,sd))
        pooled_error.append(error)
        for method in sd:pooled_scales[method].append(sd[method])
    panels.append(('pooled',np.concatenate(pooled_error),
                   {k:np.concatenate(v) for k,v in pooled_scales.items()}))
    rows=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(2,4,figsize=(13,7.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.99,bottom=.21,top=.88,wspace=.20,hspace=.30)
    fig.suptitle('Fig. 5b · interval calibration with fixed encoders',fontsize=15,y=.965)
    fig.text(.5,.92,'Each encoder pools 21 dispersion values × 120 calibration outbreaks.',ha='center',fontsize=10)
    colors={'temperature60':'#8a8a8a','wis_oof':'#2563a6'}
    for ax,(r,error,sd) in zip(axes.flat,panels):
        ax.plot([0,1],[0,1],'--',color='.35',lw=1,zorder=0)
        c95={}
        for method,s in sd.items():
            coverage=(error[:,None]<=s[:,None]*Z).mean(0)
            assert np.all(np.diff(coverage)>=0)
            ax.plot(LEVELS,coverage,'o-',ms=3.3,lw=1.5,color=colors[method])
            c95[method]=float(coverage[np.flatnonzero(LEVELS==.95)[0]])
            for level,value in zip(LEVELS,coverage):
                rows.append(dict(context_r=r,method=method,nominal_coverage=float(level),
                                 empirical_coverage=float(value),n=len(error),
                                 evaluation_scope='internal calibration; selected-candidate out-of-fold WIS; not independent testing'))
        ax.set_title('Pooled across encoders' if r=='pooled' else f'Encoder context r = {r}',fontsize=11)
        ax.text(.04,.96,f'95% intervals\nWIS: {c95["wis_oof"]:.1%}\nTemperature: {c95["temperature60"]:.1%}',
                va='top',transform=ax.transAxes,fontsize=8.3,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
        ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_aspect('equal',adjustable='box')
        ax.grid(alpha=.12)
    for ax in axes[1]:ax.set_xlabel('Nominal coverage')
    for ax in axes[:,0]:ax.set_ylabel('Empirical coverage')
    fig.legend(handles=[Line2D([],[],c=colors['temperature60'],marker='o',ms=4,label='Original temperature calibration'),
                        Line2D([],[],c=colors['wis_oof'],marker='o',ms=4,label='WIS: out-of-fold predictions'),
                        Line2D([],[],c='.35',ls='--',label='Ideal calibration')],
               loc='lower center',bbox_to_anchor=(.5,.095),ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.055,'WIS predictions use the candidate selected by five-fold CV. These are internal calibration diagnostics,',ha='center',fontsize=9)
    fig.text(.5,.03,'not independent test results. Some historical calibration outbreaks also selected encoder checkpoints.',ha='center',fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/fig5b_calibration_reliability.{ext}',dpi=240)
    plt.close(fig)
    with ((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/coverage_by_nominal_level.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_path=(PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/reliability_validation.json')
    write_path.write_text(json.dumps(dict(status='passed',n_encoder_panels=7,pooled_panel=True,
        n_calibration_outbreaks=17640,frozen_calibrators_unchanged=True,
        nominal_levels=LEVELS.tolist(),coverage_monotonic=True,
        files={str(p.relative_to((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201'))):sha(p) for p in [(PACKAGE_ROOT / 'codes/fig5b/plot_reliability.py'),
            (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/fig5b_calibration_reliability.png'),(PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/fig5b_calibration_reliability.pdf'),
            (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/coverage_by_nominal_level.csv')]}),indent=2)+'\n')
    for row in rows:
        if row['nominal_coverage']==.95:
            print(row['context_r'],row['method'],f'{row["empirical_coverage"]:.3%}')


if __name__=='__main__':main()
