"""Reproduce the two-panel renewal comparison from verified per-outbreak results.

The default is explicitly the historical temperature-calibrated comparison.
An updated input may be plotted with --input and --gnn-label after WIS is fitted.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/codex_renewal_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RUN = (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')
ROOT = PACKAGE_ROOT
SOURCE = (PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv')
METHODS = [('gnn','#16a085','BLL-GNN (temperature)'),
           ('national','#c0392b','renewal national'),
           ('outbreak-cities','#e67e22','renewal outbreak-cities')]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=(PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv'))
    parser.add_argument('--gnn-label',default='BLL-GNN (temperature)')
    parser.add_argument('--stem',default='renewal_comparison_original_temperature')
    args=parser.parse_args()
    with args.input.open() as handle:
        rows=[{k:float(v) for k,v in r.items()} for r in relocated_dict_reader(handle)]
    assert len(rows)==400
    original=np.genfromtxt((PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv'),delimiter=',',names=True)
    # Figure panel (a) and comparator intervals remain unchanged under recalibration.
    for key in ['gnn_med','national_med','national_lo','national_hi',
                'outbreak-cities_med','outbreak-cities_lo','outbreak-cities_hi']:
        assert np.array_equal(np.array([r[key] for r in rows]),original[key.replace('-','')])
    values=np.array(sorted({r['true_r'] for r in rows}))
    assert len(values)==8
    rs=np.array([r for r in values if not np.isclose(r,.286)])
    methods=[(k,c,args.gnn_label if k=='gnn' else label) for k,c,label in METHODS]
    groups={float(r):[row for row in rows if row['true_r']==r] for r in values}
    assert all(len(group)==50 for group in groups.values())
    for row in rows:
        for key,_,_ in methods:
            assert 0<row[key+'_lo']<=row[key+'_med']<=row[key+'_hi']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.linewidth':.9,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,(a1,a2)=plt.subplots(1,2,figsize=(14,6))
    lim=[.012,6.]
    a1.set_xscale('log');a1.set_yscale('log')
    a1.plot(lim,lim,'--',color='.5',lw=1.5,zorder=1)
    for key,color,label in methods:
        data=[[row[key+'_med'] for row in groups[r]] for r in rs]
        bp=a1.boxplot(data,positions=rs,widths=rs*.14,manage_ticks=False,
            patch_artist=True,showfliers=True,medianprops=dict(color='k',lw=1.),
            whiskerprops=dict(color=color,lw=1.),capprops=dict(color=color),
            boxprops=dict(color=color,lw=.8),
            flierprops=dict(marker='o',markersize=3,mfc=color,mec=color,alpha=.5))
        for box in bp['boxes']:
            box.set_facecolor(color);box.set_alpha(.35)
        a1.plot(rs,[np.median(d) for d in data],marker='s',color=color,ms=7,lw=1.6,
                zorder=6,mec='k',mew=.4)
    a1.set_xlim(lim);a1.set_ylim(lim);a1.set_aspect('equal')
    a1.set_xticks(rs);a1.set_xticklabels([f'{r:g}' for r in rs])
    yticks=[.02,.05,.1,.2,.5,1,2]
    a1.set_yticks(yticks);a1.set_yticklabels([f'{r:g}' for r in yticks])
    a1.set_xlabel('true dispersion  r  (= k)')
    a1.set_ylabel('estimated r  (per-outbreak median)')
    a1.set_title('(a)  Accuracy on held-out test set',loc='left',fontweight='bold')
    a1.grid(True,which='both',alpha=.15)
    a1.legend(handles=[Line2D([],[],color='.5',ls='--',lw=1.5,label='perfect prediction (y = x)')]
              +[Patch(facecolor=c,alpha=.45,label=label) for _,c,label in methods],
              fontsize=9,loc='upper left')
    x=np.arange(len(rs));width=.8/len(methods)
    a2.axhline(.95,ls='--',color='.4',lw=1.3,zorder=1,label='nominal 0.95')
    coverage=[]
    for j,(key,color,label) in enumerate(methods):
        covered=[sum(row[key+'_lo']<=r<=row[key+'_hi'] for row in groups[r]) for r in rs]
        rates=np.array(covered)/50
        a2.bar(x+(j-1)*width,rates,width=width,color=color,alpha=.85,
               edgecolor='k',linewidth=.4,label=label)
        coverage.extend(dict(method=key,true_r=float(r),n=50,n_covered=int(n),coverage95=float(q))
                        for r,n,q in zip(rs,covered,rates))
    a2.set_xticks(x);a2.set_xticklabels([f'{r:g}' for r in rs])
    a2.set_ylim(0,1.08)
    a2.set_xlabel('true dispersion  r  (= k)');a2.set_ylabel('95% CI coverage')
    a2.set_title('(b)  Interval coverage',loc='left',fontweight='bold')
    a2.grid(True,axis='y',alpha=.18);a2.legend(fontsize=9,loc='lower center')
    fig.tight_layout()
    fig.canvas.draw()
    boxes=[a.get_window_extent(fig.canvas.get_renderer()).bounds for a in (a1,a2)]
    assert boxes[0][0]+boxes[0][2]<boxes[1][0]
    out=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/figures');out.mkdir(exist_ok=True)
    for extension in ['png','pdf']:
        fig.savefig(out/f'{args.stem}.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    results=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results')
    with (results/f'{args.stem}_coverage.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(coverage[0]))
        writer.writeheader();writer.writerows(coverage)
    metadata=dict(source=str(args.input),source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        gnn_uncertainty=args.gnn_label,n_test=400,n_per_r=50,displayed_r=rs.tolist(),
        omitted_r=.286,omission_reason='Original layout omits the near-duplicate 0.286 category',
        point_estimates_unchanged=True,comparator_intervals_unchanged=True,
        calibration_outbreaks_used_in_this_plot=False if args.input==(PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv') else 'See WIS fit provenance',
        plotted_coverage=coverage,outputs={ext:hashlib.sha256((out/f'{args.stem}.{ext}').read_bytes()).hexdigest()
                                          for ext in ['png','pdf']})
    (results/f'{args.stem}_validation.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'figures':str(out),'gnn_uncertainty':args.gnn_label,'n_test':400,
                      'coverage_by_r':{str(r):{d['method']:d['coverage95'] for d in coverage if d['true_r']==r}
                                       for r in rs}},indent=2))


if __name__=='__main__':
    main()
