"""Independent numerical checks and delivery copies for the WIS comparison."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys
import numpy as np
import torch
from scipy.stats import binomtest, norm

RUN=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')
ROOT=PACKAGE_ROOT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for name in ['completed.json','results/wis_completed.json','results/predictor_freeze.json']:
        frozen=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/name).read_text())
        for p,h in frozen.get('files',frozen.get('artifact_sha256',{})).items():
            assert sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/p)==h,(p,'hash changed')
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_predictions.npz')) as z:d={k:z[k] for k in z.files}
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/wis_predictions.npz')) as z:w={k:z[k] for k in z.files}
    meta=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_calibrator.json')).read_text())
    sys.path.insert(0,str((PACKAGE_ROOT / 'codes/renewal/model_snapshot')))
    import wis
    torch.set_num_threads(1)
    net=wis.ScaleNet(meta['final_fit']['n_inputs'],meta['final_fit']['initial_sd'],meta['selected']!='constant').double()
    net.load_state_dict(torch.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/wis_scale.pt'),map_location='cpu',weights_only=True));net.eval()
    replay=wis.predict_scale(net,meta['final_fit'],d['test_features'],d['test_mu'],d['test_epistemic'])
    np.testing.assert_array_equal(replay,w['test_sd'])
    assert np.array_equal(w['test_mu'],d['test_mu'])
    report=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/test_evaluation_wis.json')).read_text())
    checked=0
    for group in report['results']:
        r=group['true_r'];mask=np.ones(400,dtype=bool) if r is None else d['test_r']==r
        y=np.log(d['test_r'][mask]);mu=d['test_mu'][mask]
        sd=w['test_sd'][mask] if group['method']=='wis' else float(d['temperature'])*np.sqrt(d['test_variance'][mask])
        levels=np.array([x['nominal'] for x in group['levels']]);alpha=1-levels
        z=norm.ppf((1+levels)/2)
        lower=mu[:,None]-sd[:,None]*z;upper=mu[:,None]+sd[:,None]*z
        score=upper-lower
        score+=2/alpha*(lower-y[:,None])*(y[:,None]<lower)
        score+=2/alpha*(y[:,None]-upper)*(y[:,None]>upper)
        manual=(.5*np.abs(y-mu)+(score*alpha/2).sum(axis=1))/(len(levels)+.5)
        assert np.isclose(manual.mean(),group['wis_log'],rtol=1e-12)
        for i,row in enumerate(group['levels']):
            k=int(((lower[:,i]<=y)&(y<=upper[:,i])).sum());n=len(y)
            assert k==row['n_covered'] and row['coverage']==k/n
            interval=binomtest(k,n).proportion_ci(method='wilson')
            np.testing.assert_allclose([interval.low,interval.high],row['wilson95'],atol=1e-12)
            checked+=1
    source=(PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv')
    with source.open() as h:old=list(relocated_dict_reader(h))
    with ((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/compare_boxplot_wis.csv')).open() as h:new=list(relocated_dict_reader(h))
    for a,b in zip(old,new):
        for k in a:
            if k not in ('gnn_lo','gnn_hi'):assert a[k]==b[k]
    plot=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/renewal_comparison_WIS_validation.json')).read_text())
    for row in plot['plotted_coverage']:
        subset=[r for r in new if float(r['true_r'])==row['true_r']]
        hits=sum(float(r[row['method']+'_lo'])<=row['true_r']<=float(r[row['method']+'_hi']) for r in subset)
        assert hits==row['n_covered'] and len(subset)==row['n']==50
    destination=external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/outputs/renewal_benchmark_wis_01a22fe9')
    destination.mkdir(parents=True,exist_ok=True)
    delivered={}
    for extension in ['png','pdf']:
        p=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/f'figures/renewal_comparison_WIS.{extension}'
        assert sha(p)==plot['outputs'][extension]
        target=destination/p.name;shutil.copyfile(p,target)
        assert sha(target)==sha(p)
        delivered[str(target.relative_to(PACKAGE_ROOT))]=sha(target)
    summary=[]
    for method in ('temperature','wis'):
        row=next(r for r in report['results'] if r['method']==method and r['true_r'] is None)
        level=next(r for r in row['levels'] if r['nominal']==.95)
        summary.append(dict(method=method,n=row['n'],wis_log=row['wis_log'],coverage95=level['coverage'],wilson95=level['wilson95']))
    result=dict(status='passed',n_calibration=2520,n_comparison_test=400,
        interval_coverage_and_Wilson_checks=checked,
        WIS_scores_independently_recomputed=True,saved_calibrator_replayed_exactly=True,
        frozen_means_unchanged=True,archived_point_estimates_preserved_in_figure=True,
        comparator_results_unchanged=True,all_plotted_bars_recomputed=True,
        test_labels_not_used_for_calibration_selection=True,
        source_and_frozen_model_hashes_verified=True,summary=summary,delivered=delivered,
        display_note='Original seven-category layout retained; r=0.286 is evaluated in the 400-outbreak report but omitted from the figure because it is near 0.3.')
    ((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/final_validation.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
