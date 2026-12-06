"""Recover the frozen renewal-benchmark head, fit fresh WIS, score saved test data."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch
from torch_geometric.data import Data, Batch

RUN=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')
ROOT=PACKAGE_ROOT
LEGACY=(PACKAGE_ROOT / 'data/renewal_reference')
CHECKPOINT=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/models/model_B_det.pt')
RESULTS=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results')
MODELS=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models')
SNAPSHOT=(PACKAGE_ROOT / 'codes/renewal/model_snapshot')
Z95=1.959963984540054
torch.set_num_threads(4)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,p)


def read_csv(path):
    with Path(path).open() as h:
        return list(relocated_dict_reader(h))


def import_snapshot():
    (PACKAGE_ROOT / 'codes/renewal/model_snapshot').mkdir(parents=True,exist_ok=True)
    sources={'gnn_det.py':(PACKAGE_ROOT / 'codes/renewal/gnn_det.py'),
             'wis.py':(PACKAGE_ROOT / 'data/analyses/fig5_wis/code/wis.py'),
             'io_utils.py':(PACKAGE_ROOT / 'data/analyses/fig5_wis/code/io_utils.py')}
    for name,source in sources.items():
        destination=(PACKAGE_ROOT / 'codes/renewal/model_snapshot')/name
        if destination.exists():
            assert sha(destination)==sha(source)
        else:
            shutil.copyfile(source,destination)
    sys.path.insert(0,str((PACKAGE_ROOT / 'codes/renewal/model_snapshot')))
    from gnn_det import GNNDet
    import wis
    return GNNDet,wis,sources


def evidence_blr(phi,y,n_iter=200):
    # Exact update order from the archived posthoc_laplace.py.
    n,dim=phi.shape
    ptp=phi.T@phi;pty=phi.T@y
    eig=np.linalg.eigvalsh(ptp);alpha,beta=1e-2,1.
    for _ in range(n_iter):
        a=alpha*np.eye(dim)+beta*ptp;ainv=np.linalg.inv(a)
        mean=beta*ainv@pty
        gamma=np.sum(beta*eig/(alpha+beta*eig))
        anew=gamma/(mean@mean+1e-12);resid=y-phi@mean
        bnew=(n-gamma)/(resid@resid+1e-12)
        if abs(anew-alpha)<1e-6*alpha and abs(bnew-beta)<1e-6*beta:
            alpha,beta=anew,bnew;break
        alpha,beta=anew,bnew
    a=alpha*np.eye(dim)+beta*ptp
    return mean,np.linalg.inv(a),alpha,beta


def prepare():
    (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models').mkdir(exist_ok=True)
    GNNDet,wis,sources=import_snapshot()
    completion=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/completed.json')).read_text())
    for name,digest in completion['artifact_sha256'].items():
        assert sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/name)==digest
    checkpoint_sha=sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/models/model_B_det.pt'))
    frozen=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/model_B_det.pt')
    if not frozen.exists():shutil.copyfile((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/models/model_B_det.pt'),frozen)
    assert sha(frozen)==checkpoint_sha
    cache=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_features.npz')
    if cache.exists():
        provenance=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/feature_provenance.json')).read_text())
        assert provenance['checkpoint_sha256']==checkpoint_sha
        assert provenance['feature_cache_sha256']==sha(cache)
        print('Frozen feature cache verified.',flush=True)
        return
    started=time.perf_counter()
    model=GNNDet(49,128,norm='batch').cpu().eval()
    model.load_state_dict(torch.load(frozen,map_location='cpu',weights_only=True))
    model.requires_grad_(False)
    W=np.load((PACKAGE_ROOT / 'data/renewal_reference/data/W_avg.npy'))
    mask=W>0;np.fill_diagonal(mask,False)
    src,dst=np.where(mask)
    ei=torch.as_tensor(np.vstack([src,dst]),dtype=torch.long)
    ew=torch.as_tensor(W[src,dst].astype(np.float32))
    sets={'train':(PACKAGE_ROOT / 'data/renewal_reference/data/train_B_cluster'),
          'calibration':(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/calibration_B'),
          'test':(PACKAGE_ROOT / 'data/renewal_reference/data/test_B_cluster')}
    arrays={}
    with torch.inference_mode():
        for name,folder in sets.items():
            rows=read_csv(folder/'labels.csv');features=[]
            for first in range(0,len(rows),64):
                batch=[]
                for row in rows[first:first+64]:
                    with gzip.open(folder/f"NewInf_{row['idx']}.npy.gz",'rb') as h:
                        counts=np.load(h,allow_pickle=False)
                    x=torch.from_numpy(np.log1p(counts[:,10:59].astype(np.float32)))
                    batch.append(Data(x=x,edge_index=ei,edge_attr=ew))
                graph=Batch.from_data_list(batch)
                features.append(model.features(graph).numpy())
                if (first//64+1)%10==0 or first+64>=len(rows):
                    print(f'FEATURES {name}: {min(first+64,len(rows))}/{len(rows)} ({time.perf_counter()-started:.1f}s)',flush=True)
            arrays[name+'_features']=np.concatenate(features)
            arrays[name+'_r']=np.array([float(d['r']) for d in rows])
            arrays[name+'_idx']=np.array([int(d['idx']) for d in rows])
    assert [len(arrays[k+'_r']) for k in sets]==[6300,2520,400]
    np.savez_compressed(cache,**arrays)
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/feature_provenance.json'),dict(
        checkpoint_sha256=checkpoint_sha,feature_cache_sha256=sha(cache),
        source_sha256={str(p.relative_to(PACKAGE_ROOT)):sha(p) for p in sources.values()},
        inputs_sha256={str(p.relative_to(PACKAGE_ROOT)):sha(p) for p in [(PACKAGE_ROOT / 'data/renewal_reference/data/W_avg.npy'),(PACKAGE_ROOT / 'data/renewal_reference/data/pop_new.csv')]},
        device='cpu',torch_version=torch.__version__,numpy_version=np.__version__,batch_size=64,
        n_features=8,feature_window=[10,59],preprocessing='float32 counts, then numpy.log1p',
        graph='Original np.where(W>0), diagonal omitted, W[src,dst] float32',
        encoder_retrained=False,elapsed_seconds=time.perf_counter()-started))
    print('FEATURE EXTRACTION COMPLETE.',flush=True)


def reconstruct():
    path=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/predictor_freeze.json')
    if path.exists():
        freeze=relocated_json_loads(path.read_text())
        assert all(sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/k)==v for k,v in freeze['files'].items())
        print('Existing reconstructed predictor freeze verified.',flush=True)
        return
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_features.npz')) as z:d={k:z[k] for k in z.files}
    perm=np.random.default_rng(0).permutation(6300)
    fit_i,cal_i=perm[:5040],perm[5040:]
    f=d['train_features'];y=np.log(d['train_r'])
    center,scale=f[fit_i].mean(0),f[fit_i].std(0)+1e-8
    design=lambda a:np.hstack([(a-center)/scale,np.ones((len(a),1))])
    mean,ainv,alpha,beta=evidence_blr(design(f[fit_i]),y[fit_i])
    prediction=lambda p:(p@mean,np.einsum('ij,jk,ik->i',p,ainv,p))
    muc,epic=prediction(design(f[cal_i]))
    temperature=float(np.quantile(np.abs(y[cal_i]-muc)/np.sqrt(1/beta+epic),.95)/Z95)
    pred={}
    for name in ('train','calibration','test'):
        mu,epi=prediction(design(d[name+'_features']))
        assert epi.min()>=0
        pred[name+'_mu']=mu;pred[name+'_epistemic']=epi
        pred[name+'_variance']=1/beta+epi
    archive=read_csv((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/results/gnn_test_predictions.csv'))
    old=np.array([[float(row[k]) for k in ('r_hat','lo','hi')] for row in archive])
    assert np.array_equal(d['test_idx'],[int(row['idx']) for row in archive])
    mu,sd=pred['test_mu'],temperature*np.sqrt(pred['test_variance'])
    replay=np.column_stack([np.exp(mu),np.exp(mu-Z95*sd),np.exp(mu+Z95*sd)])
    # Six-decimal archived CSV and CUDA -> CPU numeric variation are disclosed.
    maxrel=np.max(np.abs(replay-old)/old,axis=0)
    assert np.all(maxrel<1e-3),maxrel
    assert abs(temperature-1.090)<.001
    for r in np.unique(d['test_r']):
        mask=d['test_r']==r
        assert np.array_equal((replay[mask,1]<=r)&(r<=replay[mask,2]),
                              (old[mask,1]<=r)&(r<=old[mask,2]))
    np.savez_compressed((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/blr_head.npz'),mean=mean,Ainv=ainv,alpha=alpha,beta=beta,
                        center=center,scale=scale,fit_indices=fit_i,old_temperature_indices=cal_i)
    np.savez_compressed((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_predictions.npz'),**d,**pred,temperature=temperature,beta=beta)
    report=dict(status='passed',encoder_retrained=False,head_reconstructed_from_original_data=True,
        head_fit_n=5040,original_temperature_calibration_n=1260,reconstructed_temperature=temperature,
        logged_temperature=1.090,max_relative_error_vs_archived_csv=dict(zip(['median','lower95','upper95'],maxrel.tolist())),
        verification_tolerance_relative=.001,all_400_temperature_coverage_indicators_match=True,
        precision_note='Head reconstructed on CPU from the recovered original encoder and original outbreaks; archived results were CUDA and rounded to six decimals.',
        original_temperature_data_used_for_WIS=False,
        files={str(p.relative_to((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204'))):sha(p) for p in [(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/model_B_det.pt'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/blr_head.npz'),
            (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_features.npz'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_predictions.npz')]})
    write_json(path,report)
    print(json.dumps(report,indent=2),flush=True)


def calibrate():
    torch.set_num_threads(1)
    _,wis,_=import_snapshot()
    freeze=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/predictor_freeze.json')).read_text())
    assert all(sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/k)==v for k,v in freeze['files'].items())
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_predictions.npz')) as z:d={k:z[k] for k in z.files}
    f,mu,epi,y=d['calibration_features'],d['calibration_mu'],d['calibration_epistemic'],np.log(d['calibration_r'])
    rank=d['calibration_idx']%120
    initial_sd=1/np.sqrt(float(d['beta']))
    cv_path=(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_cross_validation.json')
    cv=relocated_json_loads(cv_path.read_text()) if cv_path.exists() else {}
    calibration_signature=hashlib.sha256(b''.join(x.tobytes() for x in (f,mu,epi,y))).hexdigest()
    for adaptive in (False,True):
        name='adaptive_8_tanh' if adaptive else 'constant'
        folds=cv.get(name,{}).get('folds',[])
        for fold in range(len(folds),5):
            val=rank%5==fold
            model,meta=wis.fit(f,mu,epi,y,~val,initial_sd,adaptive,val_mask=val,seed=20261112+fold)
            sd=wis.predict_scale(model,meta,f[val],mu[val],epi[val])
            score=float(wis.wis_numpy(y[val],mu[val],sd).mean())
            np.savez_compressed((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results')/f'oof_{name}_fold{fold}.npz',indices=np.flatnonzero(val),sd=sd)
            folds.append(dict(fold=fold,n_fit=int((~val).sum()),n_validation=int(val.sum()),
                              validation_wis=score,metadata=meta,calibration_signature=calibration_signature))
            cv[name]=dict(mean_validation_wis=float(np.mean([x['validation_wis'] for x in folds])),folds=folds)
            write_json(cv_path,cv)
            print(f'WIS CV {name} fold={fold}: score={score:.6f}; selected epoch={meta["best_epoch"]}',flush=True)
        assert all(x['calibration_signature']==calibration_signature for x in folds)
    selected=min(cv,key=lambda name:cv[name]['mean_validation_wis'])
    epochs=int(np.median([x['metadata']['best_epoch'] for x in cv[selected]['folds']]))
    net,metadata=wis.fit(f,mu,epi,y,np.ones(len(y),dtype=bool),initial_sd,
                         selected!='constant',epochs=epochs)
    torch.save(net.state_dict(),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/wis_scale.pt'))
    sd_cal=wis.predict_scale(net,metadata,f,mu,epi)
    sd_test=wis.predict_scale(net,metadata,d['test_features'],d['test_mu'],d['test_epistemic'])
    oof=np.full(len(y),np.nan)
    for fold in range(5):
        with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results')/f'oof_{selected}_fold{fold}.npz') as z:oof[z['indices']]=z['sd']
    assert np.isfinite(oof).all()
    np.savez_compressed((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/wis_predictions.npz'),calibration_sd=sd_cal,test_sd=sd_test,
                        calibration_oof_sd=oof,calibration_mu=mu,test_mu=d['test_mu'])
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_calibrator.json'),dict(
        selected=selected,cross_validation=cv,final_fit=metadata,n_calibration=2520,n_per_r=120,
        levels=wis.LEVELS.tolist(),fold_grouping='realization rank modulo 5 across all 21 dispersion values',
        objective='WIS on log r; fixed predictive means and fixed Bayesian epistemic variance',
        validation_scope='Separate fresh calibration data; five-fold CV for model/epoch selection; saved 400 test outbreaks used only afterward',
        final_fit_wis=float(wis.wis_numpy(y,mu,sd_cal).mean()),
        selected_candidate_oof_wis=float(wis.wis_numpy(y,mu,oof).mean()),
        calibration_signature=calibration_signature,model_sha256=sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/wis_scale.pt')),
        frozen_predictor_sha256=sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/predictor_freeze.json'))))
    assert all(sha((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204')/k)==v for k,v in freeze['files'].items())
    print(f'WIS FIT COMPLETE: selected {selected}, final epochs={epochs}.',flush=True)


def wilson(k,n):
    p=k/n;den=1+Z95**2/n
    mid=(p+Z95**2/(2*n))/den
    half=Z95*np.sqrt(p*(1-p)/n+Z95**2/(4*n*n))/den
    return [float(mid-half),float(mid+half)]


def evaluate():
    _,wis,_=import_snapshot()
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/frozen_predictions.npz')) as z:d={k:z[k] for k in z.files}
    with np.load((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/data/wis_predictions.npz')) as z:w={k:z[k] for k in z.files}
    assert np.array_equal(w['test_mu'],d['test_mu'])
    assert np.array_equal(w['calibration_mu'],d['calibration_mu'])
    source=(PACKAGE_ROOT / 'data/baseline/results/renewal_benchmark/compare_boxplot.csv')
    original=read_csv(source)
    archive=read_csv((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/results/gnn_test_predictions.csv'))
    assert len(original)==len(archive)==400
    for row,old in zip(original,archive):
        assert float(row['true_r'])==float(old['true_r'])
        assert float(row['gnn_med'])==float(old['r_hat'])
    mu,sd=d['test_mu'],w['test_sd']
    lo,hi=np.exp(mu-Z95*sd),np.exp(mu+Z95*sd)
    with ((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/compare_boxplot_wis.csv')).open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(original[0]));writer.writeheader()
        for i,row in enumerate(original):
            row=dict(row);row['gnn_lo']=format(lo[i],'.17g');row['gnn_hi']=format(hi[i],'.17g')
            writer.writerow(row)
    rows=[]
    test_y=np.log(d['test_r'])
    methods={'temperature':float(d['temperature'])*np.sqrt(d['test_variance']),'wis':sd}
    for name,s in methods.items():
        for r in [None,*np.unique(d['test_r'])]:
            mask=np.ones(len(mu),dtype=bool) if r is None else d['test_r']==r
            n=int(mask.sum());scores=wis.wis_numpy(test_y[mask],mu[mask],s[mask]);levels=[]
            for nominal,zscore in zip(wis.LEVELS,wis.Z):
                hit=np.abs(test_y[mask]-mu[mask])<=zscore*s[mask]
                k=int(hit.sum())
                levels.append(dict(nominal=float(nominal),n_covered=k,coverage=k/n,
                    wilson95=wilson(k,n),mean_width_log=float(np.mean(2*zscore*s[mask]))))
            rows.append(dict(method=name,true_r=None if r is None else float(r),n=n,
                             wis_log=float(scores.mean()),levels=levels))
    output=dict(n_test=400,n_per_r=50,n_calibration=2520,n_per_calibration_r=120,
        point_estimates_unchanged_in_figure=True,full_precision_WIS_means_unchanged=True,
        comparator_point_estimates_and_intervals_unchanged=True,
        reporting_note='Figure preserves the original six-decimal archived point estimates. Intervals use the verified, full-precision reconstructed predictor. CPU/CUDA replay errors are recorded in predictor_freeze.json.',
        selected_calibrator=relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_calibrator.json')).read_text())['selected'],
        results=rows)
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/test_evaluation_wis.json'),output)
    current=read_csv((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/compare_boxplot_wis.csv'))
    for old,new in zip(original,current):
        for key in old:
            if key not in ('gnn_lo','gnn_hi'):assert old[key]==new[key]
    for p in ((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/model_B_det.pt'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/cluster/models/model_B_det.pt')):
        assert sha(p)==relocated_json_loads(((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/feature_provenance.json')).read_text())['checkpoint_sha256']
    selected_rows=[r for r in rows if r['true_r'] is None]
    print(json.dumps(selected_rows,indent=2),flush=True)
    artifacts=[(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/predictor_freeze.json'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_calibrator.json'),
               (PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/test_evaluation_wis.json'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/compare_boxplot_wis.csv'),(PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/models/wis_scale.pt')]
    write_json((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204/results/wis_completed.json'),dict(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),
        files={str(p.relative_to((PACKAGE_ROOT / 'data/analyses/renewal_benchmark_wis_20261204'))):sha(p) for p in artifacts},encoder_retrained=False,
        test_used_for_calibration=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','reconstruct','calibrate','evaluate','all'])
    args=parser.parse_args()
    phases=[prepare,reconstruct,calibrate,evaluate] if args.phase=='all' else [globals()[args.phase]]
    for phase in phases:phase()
