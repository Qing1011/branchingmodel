"""Assemble paired Fig.5 WIS results without training or recalibrating models.

Two explicitly named versions: latest per target (two rebuilt panel-a encoders)
and all original deterministic panel-a encoders. Panel b is identical in both.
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
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from torch_geometric.data import Batch, Data
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

RUN = (PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')
R2 = (PACKAGE_ROOT / 'data/analyses')
OLD = (PACKAGE_ROOT / 'data/analyses/fig5_wis')
B = (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')
sys.path.insert(0,str((PACKAGE_ROOT / 'codes/fig5b')))
import wis
from gnn_det import GNNDet

Z95 = 1.959963984540054
SOURCE_HASHES = {}
RENDER = (PACKAGE_ROOT / 'generated/tmp/fig5_final_wis_20261202_render')
ORIGINAL_FIGURE = (PACKAGE_ROOT / 'data/analyses/fig5_wis/audit/manuscript_figure_identity_20261126/actual_R3_embedded_Fig5.png')
FIGURE_PIXELS = (2127, 961)
FIGURE_DPI = 400
PANEL_OFFSETS = (0, 1167)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def pin(path,expected=None):
    path=Path(path)
    actual=sha(path)
    if expected is not None:assert actual==expected,str(path)
    SOURCE_HASHES[str(path)]=actual
    return path


def read_json(path):
    return relocated_json_loads(pin(path).read_text())


def load_npz(path):
    with np.load(io.BytesIO(pin(path).read_bytes())) as f:
        return {k:f[k] for k in f.files}


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def scale(model_path,metadata,features,mu,epi):
    net=wis.ScaleNet(metadata['n_inputs'],metadata['initial_sd'],metadata['adaptive']).double().eval()
    net.load_state_dict(torch.load(pin(model_path),map_location='cpu',weights_only=True))
    return float(wis.predict_scale(net,metadata,features,np.atleast_1d(mu),np.atleast_1d(epi))[0])


def row(panel,r,target_id,median,lo,hi,mu,sd,epi,kind,n_grid,encoder,head,calibrator,target):
    result=dict(panel=panel,true_r=float(r),realisation_id=int(target_id),median=float(median),
        lo95=float(lo),hi95=float(hi),mu_logr=float(mu),sd_logr=float(sd),epistemic_variance=float(epi),
        source_kind=kind,n_grid_values=n_grid,calibration_outbreaks_per_grid_r=120,
        n_calibration=n_grid*120,seen_in_training_grid=float(r) not in (.06,.3,.6),
        encoder=str(encoder),head=str(head),calibrator=str(calibrator),target=str(target))
    assert 0<lo<=median<=hi<np.inf
    np.testing.assert_allclose([median,lo,hi],np.exp([mu,mu-Z95*sd,mu+Z95*sd]),rtol=1e-10)
    return result


@torch.no_grad()
def original_a(pairing):
    r=pairing['target_r_label'];es=pairing['target_id']
    encoder=pin(pairing['encoder_path'],pairing['encoder_sha256'])
    target=pin(pairing['target_path'],pairing['target_sha256'])
    state_path=(PACKAGE_ROOT / 'data/analyses/fig5_wis')/f'data/frozen_a_r-{r}.npz'
    state=load_npz(state_path)
    d=load_npz(pairing['archived_wis_data'])
    meta_path=Path(pairing['archived_wis_fit_metadata'])
    meta=read_json(meta_path)
    model_path=pin(meta_path.with_suffix('.pt'),meta['model_sha256'])
    signature=hashlib.sha256(b''.join(d[k].tobytes() for k in sorted(
        ['features','mu','epistemic','variance','y','rank','origin']))).hexdigest()
    assert signature==meta['calibration_data_sha256']
    assert d['features'].shape==(2520,8)
    design=np.column_stack([(d['features']-state['center'])/state['scale'],np.ones(len(d['y']))])
    np.testing.assert_allclose(design@state['m'],d['mu'],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.einsum('ij,jk,ik->i',design,state['ainv'],design),d['epistemic'],rtol=1e-12,atol=1e-12)
    for value in np.unique(d['y']):
        np.testing.assert_array_equal(np.sort(d['rank'][d['y']==value]),np.arange(240,360))
    encoder_model=GNNDet(49,128,norm='batch',dropout=.5).eval()
    encoder_model.load_state_dict(torch.load(encoder,map_location='cpu',weights_only=True))
    with gzip.open(target,'rb') as f:counts=np.load(f)
    # Reproduce the retained float32 log1p path for fully observed infections.
    x=torch.from_numpy(np.log1p(counts[:,10:59].astype(np.float32)))
    graph=Data(x=x,edge_index=torch.as_tensor(state['ei']),edge_attr=torch.as_tensor(state['ew']))
    features=encoder_model.features(Batch.from_data_list([graph])).numpy()
    np.testing.assert_allclose(features,state['target_features'],rtol=2e-5,atol=2e-5)
    mu=float(state['target_mu'][0]);epi=float(state['target_epi'][0])
    design_target=np.column_stack([(state['target_features']-state['center'])/state['scale'],np.ones(1)])
    np.testing.assert_allclose((design_target@state['m'])[0],mu,atol=1e-12)
    sd=scale(model_path,meta['final_fit'],state['target_features'],mu,epi)
    reference=list(relocated_dict_reader(pin(pairing['original_result_csv']).open()))[0]
    assert abs(np.exp(mu)-float(reference['r_hat']))<2e-5
    archived_csv=pin((PACKAGE_ROOT / 'data/analyses/fig5_wis/results/_archive_clean_build_before_original_recalibration/target_predictions.csv'))
    archived=next(a for a in relocated_dict_reader(archived_csv.open()) if a['panel']=='a' and a['true_r']==r and a['method']=='wis120')
    np.testing.assert_allclose([sd,np.exp(mu)], [float(archived['sd_logr']),float(archived['r_hat'])],rtol=1e-12)
    return row('a',r,es,np.exp(mu),np.exp(mu-Z95*sd),np.exp(mu+Z95*sd),mu,sd,epi,
               'original_encoder_archived_WIS120',21,encoder,state_path,model_path,target)


def rebuilt_a(record,original):
    base=Path(record['run_path'])
    for name in ('models/encoder_freeze.json','models/blr_freeze.json','calibration120/models/calibration_freeze.json'):
        freeze=read_json(base/name)
        for path,expected in freeze['files'].items():pin(base/path,expected)
    result=read_json(base/'calibration120/results/target_wis_inference.json')
    inference=read_json(base/'results/target_inference.json')
    assert result['median_unchanged'] and result['encoder_and_blr_frozen']
    r=str(result['true_r']);es=result['target_realisation_id']
    assert es==original['realisation_id']
    np.testing.assert_equal(result['median'],inference['median'])
    head=load_npz(base/'models/blr_head.npz')
    features=load_npz(base/'results/blr_features.npz')['target_features']
    phi=np.column_stack([(features-head['center'])/head['scale'],np.ones(1)])
    mu=float((phi@head['posterior_mean'])[0])
    epi=float(np.einsum('ij,jk,ik->i',phi,head['posterior_covariance'],phi)[0])
    np.testing.assert_allclose(mu,inference['log_median'],atol=1e-12)
    np.testing.assert_allclose(epi,inference['epistemic_variance'],atol=1e-12)
    meta=read_json(base/'calibration120/models/wis_scale.json')
    model_path=base/'calibration120/models/wis_scale.pt'
    sd=scale(model_path,meta['final_fit'],features,mu,epi)
    np.testing.assert_allclose(sd,result['calibrated_log_r_sd'],rtol=1e-12)
    return row('a',r,es,result['median'],result['wis_calibrated_lo95'],result['wis_calibrated_hi95'],
               mu,sd,epi,'rebuilt_encoder_fresh_WIS120',len(record['config']['grid_r']),base/f'models/det_r-{r}.pt',
               base/'models/blr_head.npz',model_path,original['target'])


def current_b():
    freeze=read_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_freeze.json'))
    for path,expected in freeze['files'].items():pin((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/path,expected)
    manifest=read_json((PACKAGE_ROOT / 'data/analyses/fig5_wis/FIG5B_SOURCES.json'))
    saved=list(relocated_dict_reader(pin((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/target_predictions.csv')).open()))
    rows=[]
    for a in saved:
        r=a['true_r'];source=next(x for x in manifest['records'] if x['true_r']==float(r))
        for s in source['sources'].values():pin(s['frozen_copy'],s['sha256'])
        head_path=(PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/fixed_predictor_r-{r}.npz'
        head=load_npz(head_path)
        meta=read_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'models/wis_r-{r}.json')
        mu=float(head['target_mu'][0]);epi=float(head['target_epi'][0])
        model_path=(PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'models/wis_r-{r}.pt'
        sd=scale(model_path,meta['final_fit'],head['target_features'],mu,epi)
        np.testing.assert_allclose([sd,np.exp(mu)], [float(a['sd_logr']),float(a['median'])],rtol=1e-12)
        rows.append(row('b',r,a['realisation_id'],float(a['median']),float(a['lo95']),float(a['hi95']),
            mu,sd,epi,'fixed_encoder_WIS120_20261201',21,source['sources']['checkpoint']['frozen_copy'],
            head_path,model_path,source['sources']['target']['frozen_copy']))
    return rows


def plot(rows,stem):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none'})
    width,height=FIGURE_PIXELS
    fig=plt.figure(figsize=(width/FIGURE_DPI,height/FIGURE_DPI),dpi=FIGURE_DPI)
    template=Image.open((PACKAGE_ROOT / 'data/analyses/fig5_wis/audit/manuscript_figure_identity_20261126/actual_R3_embedded_Fig5.png')).convert('RGB')
    assert template.size==FIGURE_PIXELS
    # Pixel coordinates measured from the manuscript artwork's original spines.
    # The second panel is the same geometry translated by 1167 pixels.
    axes=[fig.add_axes([(offset+245.5)/width,(height-770.5)/height,674/width,731/height])
          for offset in PANEL_OFFSETS]
    for panel,ax,offset in zip(('a','b'),axes,PANEL_OFFSETS):
        selected=sorted([x for x in rows if x['panel']==panel],key=lambda x:x['true_r'])
        for seen,color in ((True,'#87ceeb'),(False,'#9e80bf')):
            group=[x for x in selected if x['seen_in_training_grid']==seen]
            x=np.array([a['true_r'] for a in group]);y=np.array([a['median'] for a in group])
            low=np.array([a['lo95'] for a in group]);high=np.array([a['hi95'] for a in group])
            ax.errorbar(x,y,yerr=np.vstack([y-low,high-y]),fmt='o',ms=6,capsize=4,
                        color=color,elinewidth=1.5,zorder=2)
            ax.plot(x,x,'x',color='#ff5100',ms=4,mew=1.4,zorder=5)
        ax.set(xscale='log',yscale='log',xlim=(.01,6),ylim=(.01,6) if panel=='a' else (.004,40),
               xlabel='True $r$',ylabel='Inferred $r$')
        ax.set_xlabel('True $r$',fontsize=8)
        ax.set_ylabel('Inferred $r$',fontsize=8)
        # Reuse the exact a/b glyphs and positions from the original artwork.
        label=np.asarray(template.crop((offset,0,offset+75,110)))
        fig.figimage(label,xo=offset,yo=height-110,origin='upper',zorder=10)
        ax.tick_params(axis='both',which='both',labelsize=8)
        ax.legend(handles=[Line2D([],[],marker='x',ls='',c='#ff5100',mew=1.4,label='True $r$'),
            Line2D([],[],marker='o',ls='-',c='#87ceeb',label='$r$ (95% PI)'),
            Line2D([],[],marker='o',ls='-',c='#9e80bf',label='Unseen $r$ (95% PI)')],
            loc='upper left',fontsize=6,frameon=False,handlelength=1.2,handletextpad=.5)
        for a in selected:
            assert ax.get_ylim()[0]<=a['lo95']<=a['hi95']<=ax.get_ylim()[1]
    for ext in ('png','pdf','svg'):
        path=(PACKAGE_ROOT / 'generated/tmp/fig5_final_wis_20261202_render')/f'{stem}.{ext}'
        fig.savefig(path,dpi=FIGURE_DPI,facecolor='white')
        shutil.copy2(path,(PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results')/path.name)
    assert Image.open((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results')/f'{stem}.png').size==FIGURE_PIXELS
    plt.close(fig)


def render_saved(primary):
    """Layout-only update: retain saved scientific tables and captions byte for byte."""
    protected={str(p):sha(p) for p in ((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results')).iterdir()
               if p.suffix=='.csv' or p.name.endswith('_caption.txt')}
    for stem in ('fig5_wis_latest_per_target','fig5_wis_original_encoders'):
        with ((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/{stem}_data.csv').open() as f:rows=list(relocated_dict_reader(f))
        for r in rows:
            for key in ('true_r','median','lo95','hi95'):r[key]=float(r[key])
            r['seen_in_training_grid']=r['seen_in_training_grid']=='True'
        plot(rows,stem)
    for suffix in ('.png','.pdf','.svg'):
        shutil.copy2((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/{primary}{suffix}',(PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/fig5_wis_current{suffix}')
    assert all(sha(p)==h for p,h in protected.items())
    write_json((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/layout_provenance.json'),dict(
        reference=str((PACKAGE_ROOT / 'data/analyses/fig5_wis/audit/manuscript_figure_identity_20261126/actual_R3_embedded_Fig5.png')),reference_sha256=sha((PACKAGE_ROOT / 'data/analyses/fig5_wis/audit/manuscript_figure_identity_20261126/actual_R3_embedded_Fig5.png')),
        original_pixels=list(FIGURE_PIXELS),output_pixels=list(FIGURE_PIXELS),dpi=FIGURE_DPI,
        original_png_recorded_dpi=list(Image.open((PACKAGE_ROOT / 'data/analyses/fig5_wis/audit/manuscript_figure_identity_20261126/actual_R3_embedded_Fig5.png')).info['dpi']),
        physical_size_inches=[n/FIGURE_DPI for n in FIGURE_PIXELS],
        pdf_page_points=[n*72/FIGURE_DPI for n in FIGURE_PIXELS],
        panel_offsets_pixels=list(PANEL_OFFSETS),
        axes_spines_pixels=dict(left=245.5,right=919.5,top=39.5,bottom=770.5),
        panel_letters='Exact glyphs and positions reused from original artwork; plots remain vector in PDF/SVG.',
        original_style='Original 8pt axis labels/ticks, 6pt legend, 6pt point markers; no added panel titles.',
        predictive_values_and_captions_unchanged=True,protected_scientific_tables=protected,
        y_limits=dict(a=[.01,6],b=[.004,40]),
        layout_only=True,render_script_sha256=sha(__file__)))


def caption(latest):
    source=('Panel a uses replacement encoders at r=0.025 (ID1) and r=2 (ID3009), with the other five original deterministic encoders.' if latest else
            'Panel a uses all seven original deterministic encoders as a comparison.')
    return ('Figure 5 | Dispersion inference with time-varying reproduction numbers. '
        '(a) Fully observed infections. (b) Binomial-reported infections. Each panel shows one target outbreak at each '
        'of r = 0.025, 0.06, 0.1, 0.3, 0.6, 1 and 2 (realization IDs 1, 999, 1, 3019, 999, 999 and 3009). '
        'Orange crosses mark truth; circles show predictive medians and bars are central 95% WIS predictive intervals (PI). '
        'Blue indicates training-grid target values; purple indicates unseen values 0.06, 0.3 and 0.6. '+source+' '
        'All encoders use the same 21-value training dispersion grid from 0.025 to 20, with 240 fitting and 30 checkpoint-validation '
        'realizations per grid value. Each matched WIS calibrator uses 120 realizations per grid value. '
        'For the two replacement models, fitting, checkpoint validation and calibration use disjoint saved draws. '
        'For retained original models, the calibration pool contains 60 historical plus 60 additional draws and includes '
        'the 30 historical checkpoint-validation draws. The encoder, Bayesian head, predictive median and epistemic variance '
        'remain fixed during each WIS fit. No extra temperature multiplier is used. Both axes are logarithmic; panel b '
        'uses a wider vertical range to display all intervals. Selected examples and internal calibration CV do not '
        'constitute independent test coverage.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel-a',choices=['latest-per-target','original-encoders'],default='latest-per-target')
    parser.add_argument('--render-only',action='store_true',help='Resize existing figures without recomputing scientific results.')
    args=parser.parse_args()
    torch.set_num_threads(1)
    (PACKAGE_ROOT / 'generated/tmp/fig5_final_wis_20261202_render').mkdir(exist_ok=True)
    if args.render_only:
        provenance=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/source_provenance.json')).read_text())
        render_saved(provenance['primary_stem'])
        print('PASS: original 2127 x 961 pixel layout restored; all saved scientific results and captions unchanged.')
        return
    handoff=read_json((PACKAGE_ROOT / 'data/analyses/HANDOFF_FIG5A_PAIRINGS_AND_WIS_20261202.json'))
    shutil.copy2((PACKAGE_ROOT / 'data/analyses/HANDOFF_FIG5A_PAIRINGS_AND_WIS_20261202.json'),(PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/inputs/fig5a_handoff_source_snapshot.json'))
    originals=[original_a(x) for x in handoff['original_pairings']]
    latest=[x.copy() for x in originals]
    for source in handoff['current_rebuilds']:
        value=float(source['target_wis']['true_r'])
        index=next(i for i,x in enumerate(latest) if x['true_r']==value)
        latest[index]=rebuilt_a(source,latest[index])
    b=current_b()
    for rows,stem,use_latest in [(latest+b,'fig5_wis_latest_per_target',True),
                                (originals+b,'fig5_wis_original_encoders',False)]:
        assert len(rows)==14
        write_csv((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/{stem}_data.csv',rows)
        ((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/{stem}_caption.txt').write_text(caption(use_latest))
        plot(rows,stem)
    assert all(sha(p)==h for p,h in SOURCE_HASHES.items())
    primary_stem='fig5_wis_latest_per_target' if args.panel_a=='latest-per-target' else 'fig5_wis_original_encoders'
    for suffix in ('.png','.pdf','.svg','_data.csv','_caption.txt'):
        shutil.copy2((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/{primary_stem}{suffix}',(PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202')/f'results/fig5_wis_current{suffix}')
    write_json((PACKAGE_ROOT / 'data/analyses/fig5_final_wis_20261202/results/source_provenance.json'),dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),source_files=SOURCE_HASHES,
        primary=args.panel_a,primary_stem=primary_stem,versions={
        'latest_per_target':dict(panel_a='Two rebuilt encoders at .025 and 2; five original encoders; matched WIS for each.',
            panel_b='Seven current fixed encoders with WIS fitted on 1 December 2026.'),
        'original_encoders':dict(panel_a='Seven original deterministic encoders and archived matched WIS120 fits.',
            panel_b='Identical to latest_per_target.')},
        source_identity_note='Both versions use the deterministic panel-a family described in the supplied handoff, not the older VI family embedded in the historical R3 manuscript.',
        no_new_fitting=True,no_mean_correction=True,no_extra_temperature=True,
        original_source_files_unchanged=True,independent_test_outbreaks=0,
        numerical_checks=['All original encoder and target hashes match the handoff.',
            'Original-a targets re-encoded; frozen head means, calibration signatures and saved WIS target SDs replay.',
            'Both rebuilt-a encoder/BLR/calibration freeze manifests verified; target WIS intervals replay.',
            'Current-b calibration freeze verified; all seven serialized WIS target SDs replay.',
            'All 28 plotted rows have finite ordered intervals and all intervals fit within the displayed axes.']))
    print('PASS: both complete Fig.5 versions built, 14 points each; source pairings and WIS intervals verified.')
    for x in latest+b:print(x['panel'],x['true_r'],f'{x["median"]:.6f}',f'[{x["lo95"]:.6f}, {x["hi95"]:.6f}]',x['source_kind'])


if __name__=='__main__':main()
