"""Current Fig. 5 WIS calibration: seven Fig. 5a contexts above seven Fig. 5b contexts.

Reads the current figure's paired sources and saved selected-candidate OOF scales.
No fitting, simulation, temperature comparison, or aggregate across encoders.
"""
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
import os
import shutil

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/fig5_wis_calibration_2x7_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

RUN=(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203')
R2=(PACKAGE_ROOT / 'data/analyses')
MAIN=(PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')
OLD=(PACKAGE_ROOT / 'data/analyses/fig5_wis')
B=(PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')
REBUILD=(PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202')
OUT=(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results')
RENDER=(PACKAGE_ROOT / 'generated/tmp/fig5_wis_calibration_2x7_20261203_render')
LEVELS=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
Z=np.array([NormalDist().inv_cdf((1+p)/2) for p in LEVELS])
CONTEXTS=[.025,.06,.1,.3,.6,1.,2.]
COLORS={True:'#87ceeb',False:'#9e80bf'}
EXPECTED={}
SOURCES={}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def add_expected(path,digest):
    key=str(Path(path).resolve())
    if key in EXPECTED:assert EXPECTED[key]==digest,key
    EXPECTED[key]=digest


def pin(path):
    path=Path(path).resolve();digest=sha(path)
    if str(path) in EXPECTED:assert digest==EXPECTED[str(path)],str(path)
    SOURCES[str(path)]=digest
    return path


def read_json(path):return relocated_json_loads(pin(path).read_text())


def npz(path):
    with np.load(pin(path)) as f:return {k:f[k] for k in f.files}


def rows(path):
    with pin(path).open() as f:return list(relocated_dict_reader(f))


def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_csv(path,value):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(value[0]));w.writeheader();w.writerows(value)


def wis(y,mu,sd):
    a=1-LEVELS;lo=mu[:,None]-sd[:,None]*Z;hi=mu[:,None]+sd[:,None]*Z
    interval=hi-lo+2/a*(np.maximum(lo-y[:,None],0)+np.maximum(y[:,None]-hi,0))
    return (.5*abs(y-mu)+(a/2*interval).sum(axis=1))/(len(LEVELS)+.5)


def register_sources():
    validation=read_json((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/final_validation.json'));assert validation['status']=='passed'
    for path,digest in validation['artifacts'].items():add_expected((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/path,digest)
    main=read_json((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/source_provenance.json'))
    for path,digest in main['source_files'].items():add_expected(path,digest)
    b=read_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_freeze.json'))
    for path,digest in b['files'].items():add_expected((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/path,digest)
    a=read_json((PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/results/calibration/source_provenance.json'))
    for path,digest in a['source_files'].items():add_expected(path,digest)
    archival=read_json((PACKAGE_ROOT / 'data/analyses/fig5a_T_vs_WIS_all_r_20261201/provenance.json'))
    for record in archival['model_records']:
        for path,digest in record['sources'].items():add_expected(path,digest)


def load_context(row):
    r=float(row['true_r']);label=str(r);panel=row['panel']
    for key in ['encoder','head','calibrator','target']:
        assert str(Path(row[key]).resolve()) in EXPECTED,(key,row[key])
        pin(row[key])
    metadata=read_json(Path(row['calibrator']).with_suffix('.json'))
    if row['source_kind'].startswith('rebuilt'):
        root=Path(row['encoder']).parents[1]
        target=read_json(root/'calibration120/results/target_wis_inference.json')
        assert target['target_realisation_id']==int(row['realisation_id']) and target['n_selection_per_r']==30
        np.testing.assert_array_equal([float(row[k]) for k in ['median','lo95','hi95']],
            [target[k] for k in ['median','wis_calibrated_lo95','wis_calibrated_hi95']])
        d=npz(root/'calibration120/results/features_and_predictions.npz')
        sd=np.load(pin(root/f'calibration120/results/oof_sd_{metadata["chosen"]}.npy'))
        reference=rows((PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/results/calibration/coverage_curves.csv'))
        ref=[v for v in reference if float(v['encoder_target_r'])==r and v['calibration_r']=='pooled']
        ref_coverage=[float(v['observed_coverage']) for v in ref]
        assert len(ref_coverage)==11
    elif panel=='a':
        d=npz((PACKAGE_ROOT / 'data/analyses/fig5_wis')/f'data/calibration_a_r-{label}.npz')
        signature=hashlib.sha256(b''.join(d[k].tobytes() for k in sorted(
            ['features','mu','epistemic','variance','y','rank','origin']))).hexdigest()
        assert signature==metadata['calibration_data_sha256']
        sd=np.full(len(d['y']),np.nan)
        for fold in range(5):
            f=npz((PACKAGE_ROOT / 'data/analyses/fig5_wis')/f'data/oof_a_r-{label}_{metadata["chosen"]}_fold-{fold}.npz')
            np.testing.assert_array_equal(f['indices'],np.flatnonzero(d['rank']%5==fold))
            sd[f['indices']]=f['sd']
        np.testing.assert_array_equal(sd,d['sd_oof'])
        ref=rows((PACKAGE_ROOT / 'data/analyses/fig5a_T_vs_WIS_all_r_20261201/pooled_coverage_curves.csv'))
        ref_coverage=[float(next(v['observed_coverage'] for v in ref if float(v['target_r'])==r
            and v['method']=='wis_oof' and v['subset']=='all120' and float(v['nominal_coverage'])==p)) for p in LEVELS]
    else:
        d=npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/calibration_r-{label}.npz')
        sd=npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/calibration_scales_r-{label}.npz')['sd_oof_selected']
        ref=rows((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/coverage_by_nominal_level.csv'))
        ref_coverage=[float(next(v['empirical_coverage'] for v in ref if v['context_r']!='pooled'
            and float(v['context_r'])==r and v['method']=='wis_oof' and float(v['nominal_coverage'])==p)) for p in LEVELS]
    y,mu,rank=[d[k] for k in ['y','mu','rank']]
    assert y.shape==mu.shape==sd.shape==(2520,)
    assert np.all(np.isfinite(sd)) and np.all(sd>0)
    grid,counts=np.unique(y,return_counts=True)
    assert len(grid)==21 and np.all(counts==120)
    # Retained original predictors stored their log-r labels at float32 precision.
    np.testing.assert_allclose(np.exp(grid[[0,-1]]),[.025,20],rtol=2e-7)
    score=wis(y,mu,sd);cv=metadata['cross_validation'][metadata['chosen']]
    np.testing.assert_allclose(score.mean(),cv['mean_validation_wis'],rtol=1e-12)
    assert metadata['chosen']==min(metadata['cross_validation'],key=lambda k:metadata['cross_validation'][k]['mean_validation_wis'])
    for fold in cv['folds']:
        expected=fold.get('validation_wis',fold.get('mean_wis'))
        np.testing.assert_allclose(score[rank%5==fold['fold']].mean(),expected,rtol=1e-12)
    coverage=(abs(y-mu)[:,None]<=sd[:,None]*Z).mean(axis=0)
    np.testing.assert_array_equal(coverage,ref_coverage)
    assert np.all(np.diff(coverage)>=0)
    seen=row['seen_in_training_grid']=='True';assert seen==(r not in [.06,.3,.6])
    return dict(panel=panel,r=r,target_id=int(row['realisation_id']),coverage=coverage,
        seen=seen,color=COLORS[seen],source_kind=row['source_kind'],encoder=row['encoder'],calibrator=row['calibrator'],
        chosen=metadata['chosen'],n=2520,cv_mean_wis=float(score.mean()))


def draw(contexts):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,7,figsize=(14,5.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.055,right=.99,bottom=.17,top=.86,wspace=.24,hspace=.5)
    for ax,c in zip(axes.flat,contexts):
        ax.plot([0,1],[0,1],ls='--',c='#626262',lw=.85,zorder=1)
        ax.plot(LEVELS,c['coverage'],'o-',ms=3.2,lw=1.5,color=c['color'],zorder=2)
        title='1.0' if c['r']==1 else '2.0' if c['r']==2 else f'{c["r"]:g}'
        ax.set_title(f'$r = {title}$',fontsize=9,pad=6)
        ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(labelsize=6.8,length=2.5,pad=2)
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.12,lw=.5)
    for ax in axes[:,0]:ax.set_ylabel('Empirical coverage',fontsize=9,labelpad=5)
    fig.text(.055,.945,'a  Fig. 5a: fully observed infections',fontsize=11,fontweight='bold')
    fig.text(.055,.515,'b  Fig. 5b: binomial-reported infections',fontsize=11,fontweight='bold')
    fig.text(.52,.103,'Nominal coverage',ha='center',fontsize=9)
    fig.legend(handles=[Line2D([],[],c=COLORS[True],marker='o',lw=1.5,ms=3.5,label='Training-grid $r$'),
        Line2D([],[],c=COLORS[False],marker='o',lw=1.5,ms=3.5,label='Unseen $r$'),
        Line2D([],[],c='#626262',ls='--',lw=.85,label='Ideal calibration')],
        loc='lower center',bbox_to_anchor=(.52,.025),ncol=3,frameon=False,fontsize=9,handlelength=2,columnspacing=3)
    for ext in ['png','pdf','svg']:
        p=(PACKAGE_ROOT / 'generated/tmp/fig5_wis_calibration_2x7_20261203_render')/f'fig5_wis_calibration_2x7.{ext}'
        fig.savefig(p,dpi=300,facecolor='white');shutil.copy2(p,(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results')/p.name)
    plt.close(fig)


def main():
    for p in [(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results'),(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/inputs'),(PACKAGE_ROOT / 'generated/tmp/fig5_wis_calibration_2x7_20261203_render')]:p.mkdir(parents=True,exist_ok=True)
    register_sources()
    paired=rows((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/fig5_wis_current_data.csv'));assert len(paired)==14
    paired=sorted(paired,key=lambda r:(r['panel'],float(r['true_r'])))
    assert [(r['panel'],float(r['true_r'])) for r in paired]==[(p,r) for p in ['a','b'] for r in CONTEXTS]
    contexts=[load_context(row) for row in paired]
    shutil.copy2((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/fig5_wis_current_data.csv'),(PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/inputs/current_fig5_sources.csv'))
    draw(contexts)
    curves=[];summaries=[]
    for c in contexts:
        for p,v in zip(LEVELS,c['coverage']):
            curves.append(dict(panel=c['panel'],encoder_context_r=c['r'],target_id=c['target_id'],
                nominal_coverage=float(p),empirical_coverage=float(v),n=c['n'],method='selected_WIS_OOF',
                color=c['color'],seen_in_training_grid=c['seen']))
        summaries.append({k:v for k,v in c.items() if k!='coverage'}|{'coverage95':float(c['coverage'][-2])})
    write_csv((PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results/coverage_curves.csv'),curves);write_csv((PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results/panel_summary.csv'),summaries)
    ((PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results/caption.txt')).write_text('Interval calibration for the current Fig. 5 predictors. '
        'The upper row corresponds to Fig. 5a (fully observed infections) and the lower row to Fig. 5b '
        '(binomial-reported infections). Columns identify the seven encoder contexts by their target dispersion r, '
        'in the same order as Fig. 5. The upper-row r=0.025/ID1 and r=2/ID3009 panels use the latest '
        '21-grid, 30-validation replacement encoders; the other twelve predictors are unchanged. '
        'Blue identifies target r values on the training grid; purple identifies unseen values 0.06, 0.3 and 0.6. '
        'Curves use saved out-of-fold predictions from the calibration model selected by five-fold cross-validation. '
        'Each curve evaluates 21 calibration-grid dispersion values with 120 realizations per value '
        '(2,520 predictions for that encoder). Panel titles label encoder contexts; they do not indicate '
        'conditional calibration at off-grid target values. The dashed diagonal is ideal calibration. '
        'No temperature-comparison curve, extra scale multiplier or across-encoder pooled panel is shown. '
        'The same CV records selected the calibrator and epochs, so these are internal selection diagnostics '
        'rather than independent test results. Historical checkpoint-selection/calibration overlap for the '
        'retained original models is unchanged; the two replacement models use separate calibration draws.\n')
    assert len(curves)==154
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    write_json((PACKAGE_ROOT / 'data/analyses/fig5_wis_calibration_2x7_20261203/results/source_provenance.json'),dict(current_fig5=str((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/fig5_wis_current_data.csv')),
        source_files=SOURCES,script_sha256=sha(__file__),panels=summaries,
        no_model_fitting=True,new_simulations=0,temperature_results_shown=False,across_encoder_pooled_panel=False,
        n_rows=2,n_columns=7,nominal_levels=LEVELS.tolist(),colors={'training_grid':COLORS[True],'unseen':COLORS[False]},
        checks=['All 14 source identities match the validated current Fig. 5.','All selected-candidate fold WIS scores replayed.',
                'All plotted coverage values match their prior source tables exactly.','All used source hashes unchanged.']))
    print('PASS: 14 current WIS contexts, 154 coverage values, two rows, no pooled encoder panel.')
    for c in contexts:print(c['panel'],c['r'],f'{c["coverage"][-2]:.3%}',c['source_kind'])


if __name__=='__main__':main()
