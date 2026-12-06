"""Refit WIS scales for the seven verified, fixed Fig.5b predictors.

Run with the mobility_forecast Python environment. Only this run directory is
written. The historical 60 + 60 calibration pool is authenticated before fitting.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch_geometric.data import Batch, Data

import wis
from gnn_det import GNNDet

RUN = (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')
OLD = (PACKAGE_ROOT / 'data/analyses/fig5_wis')
ROOT = PACKAGE_ROOT
Z95 = 1.959963984540054
CONTEXTS = ['0.025', '0.06', '0.1', '0.3', '0.6', '1.0', '2.0']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def predict(features, head):
    phi = np.column_stack([(features - head['center']) / head['scale'], np.ones(len(features))])
    return phi @ head['m'], np.einsum('ij,jk,ik->i', phi, head['ainv'], phi)


@torch.no_grad()
def encode(model, counts, ei, ew):
    x = torch.log1p(torch.as_tensor(counts[:, 10:59] / .15, dtype=torch.float32))
    return model.features(Batch.from_data_list([Data(x=x, edge_index=ei, edge_attr=ew)])).numpy()


def prepare():
    torch.set_num_threads(1)
    manifest = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5_wis/FIG5B_SOURCES.json')).read_text())
    preparation = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5_wis/results/_archive_clean_build_before_original_recalibration/preparation.json')).read_text())
    simulation = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5_wis/results/simulation_manifest.json')).read_text())
    prior_freeze = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5_wis/results/calibration_freeze.json')).read_text())
    original_hashes = {}

    def check(path, expected):
        path = Path(path)
        assert sha(path) == expected, str(path)
        original_hashes[str(path)] = expected

    graph = manifest['frozen_graph']
    check(graph['path'], graph['sha256'])
    rho_rec = manifest['shared_inputs']['reporting_rates']
    check(rho_rec['path'], rho_rec['sha256'])
    rho = np.loadtxt(rho_rec['path'])
    w = np.loadtxt(graph['path'])
    mask = w > 0
    np.fill_diagonal(mask, False)
    i, j = np.where(mask)
    ei = np.vstack([i, j])
    ew = w[i, j].astype(np.float32)
    records = []
    for context_index, r in enumerate(CONTEXTS):
        rec = next(x for x in manifest['records'] if str(x['true_r']) == r)
        prep = next(x for x in preparation['records'] if x['panel'] == 'b' and x['context_r'] == r)
        for path, expected in prep['sources'].items():
            check(path, expected)
        for source in rec['sources'].values():
            check(source['frozen_copy'], source['sha256'])
        check(rec['frozen_bayesian_head']['path'], rec['frozen_bayesian_head']['sha256'])
        state_path = (PACKAGE_ROOT / 'data/analyses/fig5_wis') / prep['frozen_file']
        check(state_path, prep['frozen_sha256'])
        state = load_npz(state_path)
        head = load_npz(rec['frozen_bayesian_head']['path'])
        for key in ('center', 'scale', 'm', 'ainv', 'beta', 'target_features', 'target_mu', 'target_epi'):
            np.testing.assert_array_equal(state[key], head[key])
        np.testing.assert_array_equal(state['ei'], ei)
        np.testing.assert_array_equal(state['ew'], ew)
        feature_path = PACKAGE_ROOT / f'outputs/fig5b_wis/fig5b_features_r-{r}.npz'
        features = load_npz(feature_path)
        assert str(features['encoder_sha256']) == rec['sources']['checkpoint']['sha256']
        assert str(features['rho_sha256']) == hashlib.sha256(rho.tobytes()).hexdigest()
        for key, other in [('features', 'features'), ('rank', 'seed'), ('y', 'ylog')]:
            np.testing.assert_array_equal(state[key], features[other])
        np.testing.assert_array_equal(np.unique(state['rank']), np.arange(300))
        mu, epi = predict(state['features'], head)
        np.testing.assert_allclose(mu, state['mu'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(epi, state['epistemic'], rtol=1e-12, atol=1e-12)
        model = GNNDet(49, 128, norm='batch', dropout=.5).eval()
        model.load_state_dict(torch.load(rec['sources']['checkpoint']['frozen_copy'], map_location='cpu', weights_only=True))
        with gzip.open(rec['sources']['target']['frozen_copy'], 'rb') as f:
            counts = np.load(f)
        target_features = encode(model, counts, torch.as_tensor(ei), torch.as_tensor(ew))
        np.testing.assert_allclose(target_features, head['target_features'], rtol=1e-5, atol=1e-5)
        tm, te = predict(target_features, head)
        assert abs(float(np.exp(tm[0])) - rec['original_reported_median']) < rec['absolute_median_tolerance']

        hold = state['rank'] >= 240
        d = {k: [state[k][hold]] for k in ('features', 'mu', 'epistemic', 'variance', 'y', 'rank')}
        origins = [np.zeros(hold.sum(), dtype=np.int8)]
        chunks = [x for x in simulation['records'] if x['panel'] == 'b' and x['context_r'] == r]
        assert len(chunks) == 126 and sum(x['n'] for x in chunks) == 1260
        reencoded = []
        for chunk in sorted(chunks, key=lambda x: (x['grid_index'], x['start_rank'])):
            path = (PACKAGE_ROOT / 'data/analyses/fig5_wis') / chunk['file']
            check(path, chunk['sha256'])
            a = load_npz(path)
            assert str(a['frozen_input_sha256']) == prep['frozen_sha256']
            assert int(a['context_index']) == context_index
            assert int(a['grid_index']) == chunk['grid_index']
            np.testing.assert_array_equal(a['rank'], np.arange(chunk['start_rank'], chunk['start_rank'] + chunk['n']))
            label = float(state['y'][np.isclose(np.exp(state['y']), float(a['dispersion']), rtol=1e-5)][0])
            cm, ce = predict(a['features'], head)
            np.testing.assert_allclose(cm, a['mu'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ce, a['epistemic'], rtol=1e-12, atol=1e-12)
            for k in ('features', 'mu', 'epistemic', 'variance', 'rank'):
                d[k].append(a[k])
            d['y'].append(np.full(len(a['rank']), label))
            origins.append(np.ones(len(a['rank']), dtype=np.int8))
            # Replay the first reporting draw and encoder features at r=.025,1,20.
            if chunk['grid_index'] in (0, 11, 20) and chunk['start_rank'] == 300:
                raw = np.column_stack([a['initial_counts'][0], a['counts_after_day0'][0]])
                rng = np.random.default_rng([int(a['master_seed']), 1, context_index, chunk['grid_index'], 0, 1])
                reported = rng.binomial(np.rint(raw).astype(np.int64), rho).astype(np.uint32)
                np.testing.assert_array_equal(reported, a['reported_counts'][0])
                cf = encode(model, reported, torch.as_tensor(ei), torch.as_tensor(ew))
                np.testing.assert_allclose(cf[0], a['features'][0], rtol=2e-5, atol=2e-5)
                reencoded.append(chunk['grid_index'])
        data = {k: np.concatenate(v) for k, v in d.items()}
        data['origin'] = np.concatenate(origins)
        assert data['features'].shape == (2520, 8)
        for value in state['grid']:
            ii = np.isclose(np.exp(data['y']), value, rtol=1e-5)
            np.testing.assert_array_equal(np.sort(data['rank'][ii]), np.arange(240, 360))
        cached_path = (PACKAGE_ROOT / 'data/analyses/fig5_wis') / f'data/calibration_b_r-{r}.npz'
        check(cached_path, prior_freeze['files'][str(cached_path.relative_to((PACKAGE_ROOT / 'data/analyses/fig5_wis')))])
        cached = load_npz(cached_path)
        for k in data:
            np.testing.assert_array_equal(data[k], cached[k])
        np.savez_compressed((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'inputs/calibration_r-{r}.npz', **data)
        np.savez_compressed((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'inputs/fixed_predictor_r-{r}.npz', **head,
                            grid=state['grid'], original_temperature=state['original_temperature'],
                            target_variance=state['target_variance'])
        shutil.copyfile(rec['sources']['checkpoint']['frozen_copy'], (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'inputs/encoder_r-{r}.pt')
        records.append(dict(context_r=r, realisation_id=rec['realization_index'], n_calibration=2520,
                            grid=state['grid'].tolist(), original_reported_median=rec['original_reported_median'],
                            replay_median=float(np.exp(tm[0])), reencoded_grid_indices=reencoded,
                            encoder_sha256=rec['sources']['checkpoint']['sha256'],
                            head_sha256=rec['frozen_bayesian_head']['sha256'],
                            target_sha256=rec['sources']['target']['sha256']))
        print(f'Authenticated r={r}: 2520 calibration outbreaks; target and reporting/feature replays passed.', flush=True)
    input_hashes = {str(p.relative_to((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201'))): sha(p) for p in ((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/inputs')).iterdir() if p.is_file()}
    write_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/inputs/provenance.json'), dict(status='passed', records=records,
               source_files=original_hashes, input_files=input_hashes, n_calibration=17640,
               new_simulations_this_run=0, additional_saved_simulations_reused=8820,
               split='fitting ranks 0-239; calibration ranks 240-359 at each of 21 dispersion values',
               limitation='Some historical calibration outbreaks selected encoder checkpoints. No independent test set; historical as-run Rt input hashes are unavailable.'))


def fit_context(r):
    torch.set_num_threads(1)
    t0 = time.monotonic()
    d = load_npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'inputs/calibration_r-{r}.npz')
    head = load_npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'inputs/fixed_predictor_r-{r}.npz')
    initial_sd = float(1 / np.sqrt(head['beta']))
    cv, predictions = {}, {}
    for adaptive in (False, True):
        name = 'adaptive_8_tanh' if adaptive else 'constant'
        folds, oof = [], np.full(len(d['y']), np.nan)
        for fold in range(5):
            val = (d['rank'] - 240) % 5 == fold
            model, meta = wis.fit(d['features'], d['mu'], d['epistemic'], d['y'], ~val,
                                  initial_sd, adaptive, val_mask=val, seed=20261112 + fold)
            sd = wis.predict_scale(model, meta, d['features'][val], d['mu'][val], d['epistemic'][val])
            oof[val] = sd
            folds.append(dict(fold=fold, n_fit=int((~val).sum()), n_validation=int(val.sum()),
                              mean_wis=float(wis.wis_numpy(d['y'][val], d['mu'][val], sd).mean()),
                              metadata=meta))
        assert np.all(np.isfinite(oof))
        cv[name] = dict(mean_validation_wis=float(wis.wis_numpy(d['y'], d['mu'], oof).mean()), folds=folds)
        predictions[name] = oof
        print(f'r={r} {name}: CV WIS={cv[name]["mean_validation_wis"]:.6f}', flush=True)
    chosen = min(cv, key=lambda k: cv[k]['mean_validation_wis'])
    epochs = int(np.median([x['metadata']['best_epoch'] for x in cv[chosen]['folds']]))
    model, metadata = wis.fit(d['features'], d['mu'], d['epistemic'], d['y'], np.ones(len(d['y']), dtype=bool),
                              initial_sd, chosen != 'constant', epochs=epochs)
    torch.save(model.state_dict(), (PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'models/wis_r-{r}.pt')
    sd = wis.predict_scale(model, metadata, d['features'], d['mu'], d['epistemic'])
    np.savez_compressed((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'results/calibration_scales_r-{r}.npz', sd_fit=sd,
                        sd_oof_selected=predictions[chosen], **{f'sd_oof_{k}': v for k,v in predictions.items()})
    record = dict(context_r=r, chosen=chosen, cross_validation=cv, final_fit=metadata,
                  nominal_levels=wis.LEVELS.tolist(), n_calibration=len(d['y']),
                  epochs=epochs, elapsed_seconds=time.monotonic()-t0)
    write_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201') / f'models/wis_r-{r}.json', record)
    print(f'Finished r={r}: {chosen}, final epochs={epochs}, {record["elapsed_seconds"]:.1f}s', flush=True)
    return record


def freeze():
    paths = list(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/inputs')).iterdir()) + list(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/models')).iterdir()) + list(((PACKAGE_ROOT / 'codes/fig5b')).glob('*.py'))
    write_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_freeze.json'), dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        files={str(p.relative_to((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201'))):sha(p) for p in paths if p.is_file()},
        fixed_encoders=True, fixed_blr_heads=True, fixed_predictive_means=True,
        fixed_epistemic_variances=True, target_used_for_scale_selection=False,
        selection='Five-fold CV grouped by realization rank across the 21 dispersion values; constant vs adaptive residual scale; median selected epoch for full refit.'))


def score():
    frozen = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_freeze.json')).read_text())
    assert all(sha((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/k)==v for k,v in frozen['files'].items())
    provenance = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/inputs/provenance.json')).read_text())
    predictions, comparisons, diagnostics = [], [], []
    for r in CONTEXTS:
        source = next(x for x in provenance['records'] if x['context_r']==r)
        head = load_npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/fixed_predictor_r-{r}.npz')
        d = load_npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'inputs/calibration_r-{r}.npz')
        record = relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'models/wis_r-{r}.json').read_text())
        meta = record['final_fit']
        model = wis.ScaleNet(meta['n_inputs'],meta['initial_sd'],meta['adaptive']).double().eval()
        model.load_state_dict(torch.load((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'models/wis_r-{r}.pt',weights_only=True))
        mu, epi = float(head['target_mu'][0]), float(head['target_epi'][0])
        sd = float(wis.predict_scale(model,meta,head['target_features'],head['target_mu'],head['target_epi'])[0])
        temp120 = float(np.quantile(abs(d['y']-d['mu'])/np.sqrt(d['variance']),.95)/Z95)
        scales = dict(temperature60=float(head['original_temperature'])*np.sqrt(head['target_variance'][0]),
                      temperature120=temp120*np.sqrt(head['target_variance'][0]),wis120=sd)
        for method, s in scales.items():
            row = dict(true_r=float(r),realisation_id=source['realisation_id'],method=method,
                       median=float(np.exp(mu)),lo95=float(np.exp(mu-Z95*s)),hi95=float(np.exp(mu+Z95*s)),
                       mu_logr=mu,sd_logr=float(s),epistemic_variance=epi,
                       chosen_scale_model=record['chosen'],cv_wis=record['cross_validation'][record['chosen']]['mean_validation_wis'],
                       seen_in_training_grid=bool(np.any(np.isclose(head['grid'],float(r),rtol=1e-5))))
            assert 0<row['lo95']<=row['median']<=row['hi95']<np.inf
            comparisons.append(row)
            if method=='wis120': predictions.append(row)
        fitted = load_npz((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/calibration_scales_r-{r}.npz')
        methods = dict(temperature60=float(head['original_temperature'])*np.sqrt(d['variance']),
                       temperature120=temp120*np.sqrt(d['variance']),wis_full_fit=fitted['sd_fit'],
                       wis_cv_selected=fitted['sd_oof_selected'])
        for name, s in methods.items():
            for value in [None]+head['grid'].tolist():
                mask = np.ones(len(d['y']),dtype=bool) if value is None else np.isclose(np.exp(d['y']),value,rtol=1e-5)
                diagnostics.append(dict(context_r=float(r),grid_r='all' if value is None else float(value),
                    method=name,n=int(mask.sum()),mean_wis=float(wis.wis_numpy(d['y'][mask],d['mu'][mask],s[mask]).mean()),
                    coverage95=float(np.mean(abs(d['y'][mask]-d['mu'][mask])<=Z95*s[mask])),
                    mean_width_logr=float(np.mean(2*Z95*s[mask]))))
    write_csv((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/target_predictions.csv'),predictions)
    write_csv((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/target_comparison.csv'),comparisons)
    write_csv((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/calibration_diagnostics.csv'),diagnostics)
    assert all(sha(p)==h for p,h in provenance['source_files'].items())
    write_json((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201/results/numerical_validation.json'),dict(status='passed',n_encoders=7,
        n_target_predictions=7,n_calibration_outbreaks=17640,outbreaks_per_grid_r=120,
        source_hashes_unchanged=True,median_and_epistemic_variance_fixed=True,
        all_intervals_finite_positive_ordered=True,independent_test_outbreaks=0,
        validation_scope='Internal CV used for scale selection. Selected-candidate OOF results are not nested or independent test estimates.'))
    for row in predictions:
        print(f'r={row["true_r"]}: {row["median"]:.6g} [{row["lo95"]:.6g}, {row["hi95"]:.6g}] {row["chosen_scale_model"]}',flush=True)
    return predictions, comparisons, diagnostics


def plot(predictions, comparisons, diagnostics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    def draw(ax, rows, color=None, offset=1., label=None):
        for seen in (True,False):
            rr=[x for x in rows if x['seen_in_training_grid']==seen]
            x=np.array([a['true_r'] for a in rr])*offset
            y=np.array([a['median'] for a in rr])
            low=np.array([a['lo95'] for a in rr]); high=np.array([a['hi95'] for a in rr])
            c=color or ('#2563a6' if seen else '#c76b19')
            ax.errorbar(x,y,yerr=np.vstack([y-low,high-y]),fmt='o',ms=6,capsize=3,
                        color=c,mfc=c if seen else 'white',mec=c,lw=1.2,
                        label=label if seen else None)
    limits=[min(x['lo95'] for x in comparisons)*.7,max(x['hi95'] for x in comparisons)*1.5]
    fig,ax=plt.subplots(figsize=(5.7,5.2),layout='constrained')
    draw(ax,predictions)
    ax.plot([.015,3],[.015,3],ls='--',c='.5',lw=1)
    ax.set(xscale='log',yscale='log',xlim=(.017,3),ylim=limits,
           xlabel='True dispersion, r',ylabel='Inferred dispersion, r',
           title='Fig. 5b · fixed encoders, WIS calibration')
    ax.text(.04,.96,'Points: predictive medians\nBars: central 95% intervals',transform=ax.transAxes,va='top',fontsize=9)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],marker='o',ls='',c='#2563a6',label='Training-grid r'),
                       Line2D([],[],marker='o',ls='',c='#c76b19',mfc='white',label='Unseen r')],loc='lower right',frameon=False,fontsize=9)
    for ext in ('png','pdf'):fig.savefig((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/fig5b_wis_fixed.{ext}',dpi=250)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for method,color,offset,label in [('temperature60','#8a8a8a',.95,'Original temperature (60/r)'),('wis120','#2563a6',1.05,'WIS (120/r)')]:
        draw(axes[0],[x for x in comparisons if x['method']==method],color,offset,label)
    axes[0].plot([.015,3],[.015,3],ls='--',c='.5',lw=1)
    axes[0].set(xscale='log',yscale='log',xlim=(.017,3),ylim=limits,xlabel='True dispersion, r',ylabel='Inferred dispersion, r',title='Intervals for the seven original targets')
    axes[0].legend(frameon=False,fontsize=8)
    for method,color,label in [('temperature60','#8a8a8a','Temperature60: calibration'),('wis_cv_selected','#2563a6','WIS: internal CV')]:
        means=[next(x['mean_wis'] for x in diagnostics if x['context_r']==float(r) and x['grid_r']=='all' and x['method']==method) for r in CONTEXTS]
        axes[1].plot(range(7),means,'o-',color=color,label=label)
    axes[1].set(xticks=range(7),xticklabels=CONTEXTS,xlabel='Encoder context r',ylabel='Mean WIS on log r (lower is better)',title='Calibration diagnostics')
    axes[1].legend(frameon=False,fontsize=8)
    axes[1].text(.02,.03,'Internal calibration comparisons;\nnot independent test performance.',transform=axes[1].transAxes,fontsize=8)
    for ext in ('png','pdf'):fig.savefig((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/f'results/fig5b_wis_comparison.{ext}',dpi=250)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    for name in ('inputs','models','results'):((PACKAGE_ROOT / 'data/analyses/fig5b_wis_fixed_20261201')/name).mkdir(exist_ok=True)
    prepare()
    rng=np.random.default_rng(123)
    y,mu=rng.normal(size=(2,100));sd=np.exp(rng.normal(size=100))
    np.testing.assert_allclose(wis.wis_numpy(y,mu,sd),wis.wis_torch(torch.tensor(y),torch.tensor(mu),torch.tensor(sd)).numpy(),rtol=1e-12)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as executor:
        futures=[executor.submit(fit_context,r) for r in CONTEXTS]
        for future in as_completed(futures):future.result()
    freeze()
    predictions,comparisons,diagnostics=score()
    plot(predictions,comparisons,diagnostics)


if __name__=='__main__':main()
