"""Shared Fig5a context pipeline using target-specific settings and frozen artifacts.

Select the target with --context. Shared GNNDet, simulator, EpiEstim and WIS
implementations are used across contexts; historical weights and results stay fixed.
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
import copy
import csv
import gzip
import hashlib
import json
import multiprocessing
import shutil
import time
import numpy as np

CONTEXTS = ('r0.025_id1', 'r2.0_id3009')
RUN = None
CFG = {}
WORKER = {}


def configure(context):
    """Select saved per-target settings without changing any saved result."""
    global RUN, CFG, N_GRID, N_FIT, N_VAL, N_CAL, N_ENCODER
    global TARGET_FILENAME, CHECKPOINT_FILENAME
    if context not in CONTEXTS:
        raise ValueError(f'Unknown current context: {context}')
    RUN = PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202/runs' / context
    CFG = relocated_json_loads((RUN / 'config.json').read_text())
    N_GRID = len(CFG['grid_r'])
    N_FIT = N_GRID * CFG['n_fit_per_r']
    N_VAL = N_GRID * CFG['n_validation_per_r']
    N_CAL = N_GRID * CFG['n_calibration_per_r']
    N_ENCODER = N_FIT + N_VAL
    TARGET_FILENAME = f"target_NewInf_r-{CFG['target_r']}_{CFG['target_id']}.npy.gz"
    CHECKPOINT_FILENAME = f"det_r-{CFG['target_r']}.pt"


def check_saved():
    """Replay the saved target's BLR and WIS calculation using shared code."""
    import torch
    import wis_scale as W
    from statistics import NormalDist
    with np.load(RUN / 'results/blr_features.npz') as z:
        features = z['target_features']
    with np.load(RUN / 'models/blr_head.npz') as z:
        phi = np.hstack([(features-z['center'])/z['scale'], np.ones((1,1))])
        mu = phi @ z['posterior_mean']
        epi = np.einsum('ij,jk,ik->i', phi, z['posterior_covariance'], phi)
    root = RUN / 'calibration120'
    meta = relocated_json_loads((root / 'models/wis_scale.json').read_text())['final_fit']
    model = W.ScaleNet(meta['n_inputs'],meta['initial_sd'],meta['adaptive']).double().eval()
    model.load_state_dict(torch.load(root / 'models/wis_scale.pt',map_location='cpu',weights_only=True))
    sd = W.predict_scale(model,meta,features,mu,epi)
    z = NormalDist().inv_cdf(.975)
    actual = np.exp([mu[0],mu[0]-z*sd[0],mu[0]+z*sd[0]])
    saved = relocated_json_loads((root / 'results/target_wis_inference.json').read_text())
    expected = [saved['median'],saved['wis_calibrated_lo95'],saved['wis_calibrated_hi95']]
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-12)
    assert N_GRID == 21 and N_FIT == 5040 and N_VAL == 630 and N_CAL == 2520
    assert CFG['training']['max_epochs'] == 200 and CFG['training']['patience'] == 30
    print(json.dumps(dict(context=RUN.name,median=float(actual[0]),lower95=float(actual[1]),upper95=float(actual[2]),saved_result_matches=True)))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def status(stage,**values):
    write_json((RUN / 'results/status.json'),dict(stage=stage,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values))

def verify_manifest(path):
    record=relocated_json_loads(Path(path).read_text())
    for name,digest in record['files'].items():
        if name.startswith('code/'):
            # These are historical source identities. Shared executable code has
            # its own current inventory; compare the original frozen bytes here.
            import zipfile
            source_record = relocated_json_loads((PACKAGE_ROOT / 'data/reference_records/fig5a_code_at_freeze.json').read_text())
            archive = PACKAGE_ROOT / source_record['archive']
            assert sha(archive) == source_record['sha256']
            with zipfile.ZipFile(archive) as z:
                payload = z.read(source_record['members'][RUN.name][name])
            assert hashlib.sha256(payload).hexdigest() == digest, name
        else:
            assert sha(RUN/name)==digest,name

def seed_key(gi,split,rank):
    return [CFG['master_seed'],5,int(round(1000*CFG['target_r'])),CFG['target_id'],split,gi,rank]

def prepare():
    from epiestim_national import infer_rt
    path=(RUN / 'inputs/manifest.json')
    if path.exists():
        verify_manifest(path);return
    target=(RUN / 'inputs')/TARGET_FILENAME
    shutil.copy2(CFG['target_path'],target)
    with gzip.open(target,'rb') as f:
        counts=np.load(f)
    assert counts.shape==(3142,60) and np.all(counts>=0) and np.all(counts==np.rint(counts))
    assert sha(target)==CFG['target_sha256']
    with np.load(CFG['shared_source']) as z:
        w,pop=z['mobility'],z['population']
    assert w.shape==(3142,3142) and pop.shape==(3142,)
    assert np.all(w>=0) and np.all(pop>0) and np.allclose(w.sum(0),1,rtol=0,atol=1e-12)
    national=counts.sum(0)
    daily,medians,si=infer_rt(national)
    archived=np.loadtxt(CFG['archived_rt_path'])
    error=float(np.max(abs(archived-daily[:,None])))
    assert archived.shape==(60,3142) and error<2e-12
    root=(PACKAGE_ROOT / 'data/analyses/fig5a_val30_grid21_20261202')
    canonical_w=np.loadtxt(root/'codes/W_avg.csv')
    canonical_pop=np.loadtxt(root/'data/pop_new.csv')
    assert np.array_equal(w,canonical_w) and np.array_equal(pop,canonical_pop)
    np.savez_compressed((RUN / 'inputs/shared.npz'),mobility=w,population=pop)
    np.savez_compressed((RUN / 'inputs/epiestim_Rt.npz'),daily=daily,rt=np.repeat(daily[:,None],3142,axis=1),
                        national_incidence=national,window_medians=medians,serial_interval_weights=si,
                        initial_counts=counts[:,0].astype(np.int64))
    files=[target,(RUN / 'inputs/shared.npz'),(RUN / 'inputs/epiestim_Rt.npz'),(RUN / 'config.json')]
    files+=list(((PACKAGE_ROOT / 'codes/fig5a')).glob('*.py'))+[(PACKAGE_ROOT / 'data/manifests/sources/fig5a_shared_pipeline.json')]
    assert sha(CFG['historical_reference']['checkpoint'])==CFG['historical_reference']['checkpoint_sha256']
    write_json(path,dict(target_source=CFG['target_path'],target_source_sha256=sha(CFG['target_path']),
        archived_Rt_maximum_absolute_error=error,canonical_mobility_and_population_identical=True,
        epiestim=dict(si_mean=5.5,si_sd=2.5,prior_mean=5,prior_sd=5,window_days=7,
        daily_convention='Average overlapping window posterior medians; first day copies second'),
        files={str(p.relative_to(RUN)):sha(p) for p in files}))
    status('prepared',Rt_reference_error=error)
    print(f'PREPARED: original target unchanged; EpiEstim Rt matches archive, max error {error:.3g}.',flush=True)

def init_worker(context=None):
    if context is not None:
        configure(context)
    from fast_sim import precompute_dest
    with np.load((RUN / 'inputs/shared.npz')) as z:
        w,pop=z['mobility'],z['population']
    with np.load((RUN / 'inputs/epiestim_Rt.npz')) as z:
        rt,initial=z['rt'],z['initial_counts']
    dest,prob=precompute_dest(w)
    locs=np.flatnonzero(initial)
    WORKER.update(pop=pop,rt=rt,initial=initial,locs=locs,sizes=initial[locs],dest=dest,prob=prob)

def simulate_one(r,key):
    from fast_sim import simulate
    w=WORKER
    return simulate(60,3142,w['locs'],w['sizes'],r,r/(w['rt']+r),w['pop'],(3,1,5,1),
                    w['dest'],w['prob'],np.random.SeedSequence(key))

def generate_grid(gi,calibration=False):
    r=CFG['grid_r'][gi]
    if calibration:
        roles=np.full(120,2,dtype=np.uint8);ranks=np.arange(120,dtype=np.int32)
        folder=(RUN / 'calibration120/outbreaks')
    else:
        roles=np.array([0]*240+[1]*60,dtype=np.uint8)
        ranks=np.concatenate([np.arange(240),np.arange(60)]).astype(np.int32)
        folder=(RUN / 'outbreaks')
    keys=np.array([seed_key(gi,int(s),int(k)) for s,k in zip(roles,ranks)],dtype=np.uint32)
    path=folder/f'grid-{gi:02d}_r-{r}.npz'
    start=time.perf_counter()
    if path.exists():
        with np.load(path) as z:
            assert z['counts'].shape==(len(roles),3142,60) and np.array_equal(z['seed_keys'],keys)
            assert np.array_equal(z['split'],roles) and np.array_equal(z['rank'],ranks)
    else:
        counts=np.empty((len(roles),3142,60),dtype=np.int32)
        for i,key in enumerate(keys):
            a=simulate_one(r,key.tolist())
            assert a.max()<=np.iinfo(np.int32).max and a.min()>=0
            assert np.array_equal(a[:,0],WORKER['initial'])
            counts[i]=a
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,counts=counts,seed_keys=keys,split=roles,rank=ranks,r=r,grid_index=gi)
        tmp.replace(path)
    return dict(grid_index=gi,true_r=r,path=str(path.relative_to(RUN)),sha256=sha(path),
                n_outbreaks=len(roles),seconds=time.perf_counter()-start)

def generate(calibration=False):
    manifest=RUN/('calibration120/results/generation_manifest.json' if calibration else 'results/generation_manifest.json')
    if manifest.exists():
        for rec in relocated_json_loads(manifest.read_text())['records']:
            assert sha(RUN/rec['path'])==rec['sha256']
        return
    started=time.perf_counter();records=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_worker,
            initargs=(RUN.name,), mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(generate_grid,gi,calibration) for gi in range(N_GRID)]
        for future in as_completed(futures):
            rec=future.result();records.append(rec)
            status('generating_calibration' if calibration else 'generating_fitting_and_validation',
                   completed=len(records),total=N_GRID,elapsed_seconds=time.perf_counter()-started)
            print(f'GENERATED {"CALIBRATION" if calibration else "FIT/VALIDATION"} {len(records)}/{N_GRID}: r={rec["true_r"]} ({rec["seconds"]:.1f}s).',flush=True)
    records.sort(key=lambda v:v['grid_index'])
    init_worker();keys_all=set();replays=[]
    for rec in records:
        with np.load(RUN/rec['path']) as z:
            assert z['counts'].dtype==np.int32 and np.all(z['counts']>=0)
            assert np.all(z['counts'][:,:,0]==WORKER['initial'][None,:])
            keys_all.update(map(tuple,z['seed_keys'].tolist()))
            if rec['grid_index'] in [0,11,20,21]:
                for row in ([0] if calibration else [0,240]):
                    assert np.array_equal(simulate_one(rec['true_r'],z['seed_keys'][row].tolist()),z['counts'][row])
                    replays.append(dict(grid_index=rec['grid_index'],row=row,exact=True))
    n=N_CAL if calibration else N_ENCODER
    assert len(keys_all)==n
    if calibration:
        previous=set()
        for p in ((RUN / 'outbreaks')).glob('grid-*.npz'):
            with np.load(p) as z:previous.update(map(tuple,z['seed_keys'].tolist()))
        assert len(previous)==N_ENCODER and not (keys_all&previous)
    write_json(manifest,dict(records=records,n_total=n,unique_seed_keys=len(keys_all),exact_replays=replays,
               no_fitting_selection_calibration_seed_overlap=True,wall_seconds=time.perf_counter()-started,
               fit_per_r=0 if calibration else 240,validation_per_r=0 if calibration else 60,calibration_per_r=120 if calibration else 0))

def cache():
    info=(RUN / 'data/cache_manifest.json')
    if info.exists():
        verify_manifest(info);return
    start=time.perf_counter();path=(RUN / 'data/features_log1p.npy');tmp=path.with_suffix('.tmp.npy')
    x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(N_ENCODER,3142,49))
    y,roles,ranks,grid=[],[],[],[];offset=0
    for rec in relocated_json_loads(((RUN / 'results/generation_manifest.json')).read_text())['records']:
        assert sha(RUN/rec['path'])==rec['sha256']
        with np.load(RUN/rec['path']) as z:
            block=np.log1p(z['counts'][:,:,10:59].astype(np.float32))
            assert np.all(np.isfinite(block))
            x[offset:offset+300]=block
            y.extend([np.log(rec['true_r'])]*300);roles.extend(z['split']);ranks.extend(z['rank']);grid.extend([rec['grid_index']]*300)
        offset+=300
    assert offset==N_ENCODER
    x.flush();del x;tmp.replace(path)
    labels=(RUN / 'data/labels_and_roles.npz')
    np.savez_compressed(labels,ylog=np.array(y,dtype=np.float32),split=np.array(roles,dtype=np.uint8),
                        rank=np.array(ranks),grid_index=np.array(grid))
    write_json(info,dict(shape=[N_ENCODER,3142,49],files={str(p.relative_to(RUN)):sha(p) for p in [path,labels]},
                        preprocessing=CFG['preprocessing'],seconds=time.perf_counter()-start))
    print(f'CACHE READY: {N_FIT:,} fitting and {N_VAL:,} checkpoint-selection graphs.',flush=True)

def graph_inputs():
    import torch
    with np.load((RUN / 'inputs/shared.npz')) as z:w=z['mobility']
    mask=w>0;np.fill_diagonal(mask,False);a,b=np.where(mask)
    return torch.tensor(np.vstack([a,b])),torch.tensor(w[a,b],dtype=torch.float32)

def torch_save(value,path):
    import torch
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)

def train():
    import torch
    from torch_geometric.data import Data,Batch
    from gnn_det import GNNDet
    if ((RUN / 'models/encoder_freeze.json')).exists():
        verify_manifest((RUN / 'models/encoder_freeze.json'));return
    assert torch.backends.mps.is_available(),'Native MPS required'
    cfg=CFG['training'];torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed']);torch.mps.manual_seed(cfg['seed'])
    device='mps';ei,ew=graph_inputs()
    x=np.load(CFG['reused_feature_cache'],mmap_mode='r')
    with np.load((RUN / 'data/labels_and_roles.npz')) as z:y,split,grid,rank=z['ylog'],z['split'],z['grid_index'],z['rank']
    fitting=np.flatnonzero((split==0)&(grid<N_GRID))
    validation=np.flatnonzero((split==1)&(grid<N_GRID)&(rank<CFG['n_validation_per_r']))
    assert len(fitting)==N_FIT and len(validation)==N_VAL
    def batch(rows,dev):
        block=torch.from_numpy(np.array(x[rows],copy=True));labels=torch.from_numpy(y[rows].copy())
        return Batch.from_data_list([Data(x=block[j],edge_index=ei,edge_attr=ew,y=labels[j].view(1)) for j in range(len(rows))]).to(dev)
    @torch.no_grad()
    def evaluate(model,rows,dev):
        model.eval();pred=[]
        for i in range(0,len(rows),64):pred.append(model(batch(rows[i:i+64],dev)).view(-1).cpu().numpy())
        pred=np.concatenate(pred);assert np.all(np.isfinite(pred))
        return float(np.mean((pred.astype(float)-y[rows])**2)),pred
    model=GNNDet(49,128,norm='batch',dropout=.5).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5,min_lr=1e-6)
    best,best_epoch,start_epoch=float('inf'),0,1;history=[]
    checkpoint=(RUN / 'models')/CHECKPOINT_FILENAME;last=(RUN / 'models/last_training_state.pt')
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);sch.load_state_dict(saved['scheduler'])
        for state in opt.state.values():
            for key,v in state.items():
                if torch.is_tensor(v) and key!='step':state[key]=v.to(device)
        best,best_epoch,start_epoch,history=saved['best'],saved['best_epoch'],saved['epoch']+1,saved['history']
        torch.set_rng_state(saved['cpu_rng']);torch.mps.set_rng_state(saved['mps_rng'])
        print(f'RESUME training at epoch {start_epoch}.',flush=True)
    for epoch in range(start_epoch,cfg['max_epochs']+1):
        start=time.perf_counter();model.train();squared,n=0.,0
        order=fitting[torch.randperm(len(fitting)).numpy()]
        for i in range(0,len(order),cfg['batch_size']):
            b=batch(order[i:i+cfg['batch_size']],device);opt.zero_grad(set_to_none=True)
            pred=model(b).view(-1);loss=torch.nn.functional.mse_loss(pred,b.y.view(-1))
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']);opt.step()
            squared+=float(loss.detach().cpu())*len(b.y);n+=len(b.y)
        vm,_=evaluate(model,validation,device);sch.step(vm)
        if vm<best:
            best,best_epoch=vm,epoch
            torch_save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},checkpoint)
        seconds=time.perf_counter()-start
        history.append(dict(epoch=epoch,train_mse=squared/n,validation_mse=vm,best_validation_mse=best,
                            best_epoch=best_epoch,learning_rate=opt.param_groups[0]['lr'],seconds=seconds))
        torch_save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),
                        scheduler=sch.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,history=history,
                        cpu_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state()),last)
        write_json((RUN / 'results/training_history.json'),history)
        status('training',epoch=epoch,max_epochs=cfg['max_epochs'],best_epoch=best_epoch,best_validation_mse=best,
               current_validation_mse=vm,epoch_seconds=seconds,epochs_without_improvement=epoch-best_epoch)
        print(f'EPOCH {epoch:03d}/{cfg["max_epochs"]} fitMSE={squared/n:.5f} valMSE={vm:.5f} BEST={best:.5f}@{best_epoch} '
              f'lr={opt.param_groups[0]["lr"]:.2g} time={seconds:.1f}s patience={epoch-best_epoch}/{cfg["patience"]}',flush=True)
        if epoch-best_epoch>=cfg['patience']:
            print(f'EARLY STOP after epoch {epoch}; retained epoch {best_epoch}.',flush=True);break
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    selected_mse,pred_mps=evaluate(model,validation,device)
    cpu_model=GNNDet(49,128,norm='batch',dropout=.5).eval()
    cpu_model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    cpu_mse,pred_cpu=evaluate(cpu_model,validation,'cpu')
    difference=float(np.max(abs(pred_mps-pred_cpu)))
    assert abs(selected_mse-best)<1e-5 and difference<2e-4
    assert all(torch.isfinite(v).all() for v in cpu_model.state_dict().values())
    by_r=[]
    for gi,r in enumerate(CFG['grid_r']):
        mask=grid[validation]==gi;assert mask.sum()==CFG['n_validation_per_r']
        by_r.append(dict(true_r=r,n=CFG['n_validation_per_r'],log_r_mse=float(np.mean((pred_cpu[mask]-y[validation][mask])**2))))
    result=dict(status='passed',n_training=N_FIT,n_checkpoint_selection=N_VAL,validation_per_r=CFG['n_validation_per_r'],max_epochs=cfg['max_epochs'],
        patience=cfg['patience'],epochs_completed=history[-1]['epoch'],selected_epoch=best_epoch,validation_log_r_mse=selected_mse,
        validation_log_r_rmse=float(np.sqrt(selected_mse)),validation_log_r_R2=1-selected_mse/float(np.var(y[validation].astype(float))),
        cpu_reload_validation_mse=cpu_mse,maximum_cpu_mps_log_prediction_difference=difference,
        training_epoch_seconds_total=sum(row['seconds'] for row in history),checkpoint_sha256=sha(checkpoint),
        by_training_r=by_r,interpretation='Checkpoint-selection scores only; no independent test performance claim')
    np.savez_compressed((RUN / 'results/validation_predictions.npz'),predictions_mps=pred_mps,predictions_cpu=pred_cpu,rows=validation,y=y[validation])
    write_json((RUN / 'results/training_summary.json'),result)
    frozen=[checkpoint,(RUN / 'config.json'),(RUN / 'inputs/manifest.json'),(RUN / 'results/generation_manifest.json'),
            (RUN / 'data/cache_manifest.json'),(RUN / 'results/training_summary.json'),(RUN / 'results/validation_predictions.npz')]
    write_json((RUN / 'models/encoder_freeze.json'),dict(files={str(p.relative_to(RUN)):sha(p) for p in frozen}))
    status('encoder_frozen',**result)
    print(f'ENCODER FROZEN: epoch {best_epoch}, validation log-r RMSE {np.sqrt(selected_mse):.6f}.',flush=True)

def evidence_blr(phi,y):
    # Retain the evidence update used by the previous Fig5a inference.
    n,m=phi.shape;ptp=phi.T@phi;pty=phi.T@y;eig=np.linalg.eigvalsh(ptp);alpha,beta=.01,1.
    converged=False
    for iteration in range(200):
        cov=np.linalg.inv(alpha*np.eye(m)+beta*ptp);mean=beta*cov@pty
        gamma=np.sum(beta*eig/(alpha+beta*eig))
        anew=gamma/(mean@mean+1e-12);residual=y-phi@mean;bnew=(n-gamma)/(residual@residual+1e-12)
        if abs(anew-alpha)<1e-6*alpha and abs(bnew-beta)<1e-6*beta:
            alpha,beta=anew,bnew;converged=True;break
        alpha,beta=anew,bnew
    cov=np.linalg.inv(alpha*np.eye(m)+beta*ptp)
    assert converged and alpha>0 and beta>0 and np.all(np.linalg.eigvalsh(cov)>0)
    assert np.max(abs(beta*cov@pty-mean))<1e-5
    return mean,cov,alpha,beta,iteration+1

def extract_features(calibration=False):
    import torch
    from torch_geometric.data import Data,Batch
    from gnn_det import GNNDet
    torch.set_num_threads(4);assert torch.backends.mps.is_available()
    model=GNNDet(49,128,norm='batch',dropout=.5)
    model.load_state_dict(torch.load((RUN / 'models')/CHECKPOINT_FILENAME,map_location='cpu',weights_only=True))
    model.eval().requires_grad_(False).to('mps');ei,ew=graph_inputs()
    @torch.no_grad()
    def encode(x,device='mps'):
        block=torch.from_numpy(np.array(x,copy=True))
        batch=Batch.from_data_list([Data(x=v,edge_index=ei,edge_attr=ew) for v in block]).to(device)
        return model.features(batch).cpu().numpy()
    if calibration:
        features=[]
        for rec in relocated_json_loads(((RUN / 'calibration120/results/generation_manifest.json')).read_text())['records']:
            with np.load(RUN/rec['path']) as z:x=np.log1p(z['counts'][:,:,10:59].astype(np.float32))
            for i in range(0,120,64):features.append(encode(x[i:i+64]))
        return np.concatenate(features)
    x=np.load(CFG['reused_feature_cache'],mmap_mode='r')
    with np.load((RUN / 'data/labels_and_roles.npz')) as z:rows=np.flatnonzero((z['split']==0)&(z['grid_index']<N_GRID));y=z['ylog'][rows].astype(float)
    features=[]
    for i in range(0,len(rows),64):features.append(encode(x[rows[i:i+64]]))
    with gzip.open((RUN / 'inputs')/TARGET_FILENAME,'rb') as f:counts=np.load(f)
    target=np.log1p(counts[:,10:59].astype(np.float32))[None,:,:]
    ft=encode(target);model.to('cpu');ft_cpu=encode(target,'cpu')
    return np.concatenate(features),rows,y,ft,ft_cpu

def infer():
    verify_manifest((RUN / 'models/encoder_freeze.json'))
    if ((RUN / 'models/blr_freeze.json')).exists():verify_manifest((RUN / 'models/blr_freeze.json'));return
    features,rows,y,ft,ft_cpu=extract_features()
    assert features.shape==(N_FIT,8) and np.all(np.isfinite(features))
    center,scale=features.mean(0),features.std(0)+1e-8
    def design(f):return np.hstack([(f-center)/scale,np.ones((len(f),1))])
    mean,cov,alpha,beta,iterations=evidence_blr(design(features),y)
    phi=design(ft);mu=float((phi@mean)[0]);epi=float((phi@cov@phi.T)[0,0]);sd=np.sqrt(1/beta+epi)
    cpu_median=float(np.exp((design(ft_cpu)@mean)[0]));median=float(np.exp(mu))
    assert abs(cpu_median/median-1)<2e-4
    head=(RUN / 'models/blr_head.npz')
    np.savez(head,center=center,scale=scale,posterior_mean=mean,posterior_covariance=cov,alpha=alpha,beta=beta,fitting_rows=rows)
    np.savez_compressed((RUN / 'results/blr_features.npz'),fitting_features=features,fitting_rows=rows,target_features=ft,cpu_target_features=ft_cpu)
    result=dict(true_r=CFG['target_r'],target_realisation_id=CFG['target_id'],median=median,log_median=mu,raw_lo95=float(np.exp(mu-1.959963984540054*sd)),
        raw_hi95=float(np.exp(mu+1.959963984540054*sd)),raw_log_r_sd=float(sd),epistemic_variance=epi,
        evidence_alpha=float(alpha),evidence_beta=float(beta),evidence_iterations=iterations,
        cpu_target_median=cpu_median,cpu_mps_relative_difference=abs(cpu_median/median-1),
        fitting_outbreaks=N_FIT,checkpoint_selection_outbreaks=N_VAL,affine_mean_correction=False,calibrated=False,
        encoder_frozen=True,checkpoint_sha256=sha((RUN / 'models')/CHECKPOINT_FILENAME))
    write_json((RUN / 'results/target_inference.json'),result)
    with ((RUN / 'results/target_inference.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result));writer.writeheader();writer.writerow(result)
    files=[head,(RUN / 'results/blr_features.npz'),(RUN / 'results/target_inference.json'),(RUN / 'results/target_inference.csv')]
    write_json((RUN / 'models/blr_freeze.json'),dict(files={str(p.relative_to(RUN)):sha(p) for p in files}))
    verify_manifest((RUN / 'models/encoder_freeze.json'))
    print(f'RAW TARGET INFERENCE: median={median:.8f}; 95% interval [{result["raw_lo95"]:.8f},{result["raw_hi95"]:.8f}].',flush=True)

def calibrate():
    import torch
    from statistics import NormalDist
    import wis_scale as C
    verify_manifest((RUN / 'models/encoder_freeze.json'));verify_manifest((RUN / 'models/blr_freeze.json'))
    out=(RUN / 'calibration120')
    if (out/'results/target_wis_inference.json').exists():
        verify_manifest(out/'models/calibration_freeze.json');return
    fpath=out/'results/features_and_predictions.npz'
    if not fpath.exists():
        features=extract_features(calibration=True)
        with np.load((RUN / 'models/blr_head.npz')) as z:
            phi=np.hstack([(features-z['center'])/z['scale'],np.ones((len(features),1))]);mu=phi@z['posterior_mean']
            epi=np.einsum('ij,jk,ik->i',phi,z['posterior_covariance'],phi);beta=float(z['beta'])
        assert features.shape==(N_CAL,8) and np.all(np.isfinite(features)) and np.all(epi>=0)
        np.savez_compressed(fpath,features=features,mu=mu,epistemic=epi,beta=beta,
            y=np.repeat(np.log(CFG['grid_r']),120),rank=np.tile(np.arange(120),N_GRID))
    with np.load(fpath) as z:features,mu,epi,y,rank=[z[k] for k in ['features','mu','epistemic','y','rank']];initial_sd=1/np.sqrt(float(z['beta']))
    torch.set_num_threads(1);cv={}
    for name,adaptive in [('constant',False),('adaptive_8_tanh',True)]:
        folds=[];oof=np.empty(len(y))
        for fold in range(5):
            val=rank%5==fold
            model,meta=C.fit(features,mu,epi,y,~val,initial_sd,adaptive,val_mask=val,seed=20261112+fold)
            sd=C.predict_scale(model,meta,features[val],mu[val],epi[val]);oof[val]=sd
            score=float(C.wis_numpy(y[val],mu[val],sd).mean())
            folds.append(dict(fold=fold,n_fit=int((~val).sum()),n_validation=int(val.sum()),validation_wis=score,metadata=meta))
            status('calibrating',candidate=name,fold=fold+1,total_folds=5)
            print(f'WIS {name} fold {fold+1}/5: {score:.6f}, epoch {meta["best_epoch"]}.',flush=True)
        assert np.all(np.isfinite(oof)) and np.all(oof>0)
        np.save(out/f'results/oof_sd_{name}.npy',oof)
        cv[name]=dict(mean_validation_wis=float(C.wis_numpy(y,mu,oof).mean()),folds=folds,
                      coverage95=float(np.mean(abs(y-mu)<=NormalDist().inv_cdf(.975)*oof)))
        write_json(out/'results/cross_validation.json',cv)
    chosen=min(cv,key=lambda key:cv[key]['mean_validation_wis'])
    epochs=int(np.median([v['metadata']['best_epoch'] for v in cv[chosen]['folds']]))
    model,meta=C.fit(features,mu,epi,y,np.ones(len(y),dtype=bool),initial_sd,chosen!='constant',epochs=epochs)
    state=out/'models/wis_scale.pt';torch_save(model.state_dict(),state)
    metadata=dict(chosen=chosen,cross_validation=cv,final_fit=meta,levels=C.LEVELS.tolist(),n_calibration=N_CAL,
        objective='WIS on log r; mean/encoder/BLR fixed',target_used_for_fitting_or_selection=False,
        independent_test_performance_available=False)
    write_json(out/'models/wis_scale.json',metadata)
    files=[state,out/'models/wis_scale.json',fpath,out/'results/generation_manifest.json']
    write_json(out/'models/calibration_freeze.json',dict(files={str(p.relative_to(RUN)):sha(p) for p in files},target_not_used=True))
    # Apply only after freezing the calibration fit and choice.
    with np.load((RUN / 'results/blr_features.npz')) as z:ft=z['target_features']
    with np.load((RUN / 'models/blr_head.npz')) as z:
        phi=np.hstack([(ft-z['center'])/z['scale'],np.ones((1,1))]);mt=phi@z['posterior_mean']
        et=np.einsum('ij,jk,ik->i',phi,z['posterior_covariance'],phi)
    sd=C.predict_scale(model,meta,ft,mt,et)
    reloaded=C.ScaleNet(meta['n_inputs'],meta['initial_sd'],meta['adaptive']).double().eval()
    reloaded.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
    assert np.array_equal(sd,C.predict_scale(reloaded,meta,ft,mt,et))
    median=float(np.exp(mt[0]));raw=relocated_json_loads(((RUN / 'results/target_inference.json')).read_text())
    assert median==raw['median']
    lo,hi=float(np.exp(mt[0]-NormalDist().inv_cdf(.975)*sd[0])),float(np.exp(mt[0]+NormalDist().inv_cdf(.975)*sd[0]))
    result=dict(true_r=CFG['target_r'],target_realisation_id=CFG['target_id'],median=median,wis_calibrated_lo95=lo,wis_calibrated_hi95=hi,
        calibrated_log_r_sd=float(sd[0]),raw_lo95=raw['raw_lo95'],raw_hi95=raw['raw_hi95'],
        target_truth_in_interval95=lo<=CFG['target_r']<=hi,chosen_calibrator=chosen,n_fit_per_r=240,n_selection_per_r=CFG['n_validation_per_r'],
        n_calibration_per_r=120,n_calibration=N_CAL,cv_mean_wis_log_r=cv[chosen]['mean_validation_wis'],
        cv_coverage95=cv[chosen]['coverage95'],raw_calibration_sample_wis=float(C.wis_numpy(y,mu,np.sqrt(initial_sd**2+epi)).mean()),
        median_unchanged=True,encoder_and_blr_frozen=True,independent_test_results=False,
        interpretation='CV scores select the calibration model and epoch; they are not independent test performance.')
    write_json(out/'results/target_wis_inference.json',result)
    with (out/'results/target_wis_inference.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result));writer.writeheader();writer.writerow(result)
    for manifest in [(RUN / 'models/encoder_freeze.json'),(RUN / 'models/blr_freeze.json'),out/'models/calibration_freeze.json']:
        verify_manifest(manifest)
    print('WIS TARGET INFERENCE: '+json.dumps(result),flush=True)

def finish():
    import torch
    import torch_geometric
    for manifest in [(RUN / 'inputs/manifest.json'),(RUN / 'models/encoder_freeze.json'),(RUN / 'models/blr_freeze.json'),
                     (RUN / 'calibration120/models/calibration_freeze.json'),(RUN / 'data/cache_manifest.json')]:
        verify_manifest(manifest)
    result=relocated_json_loads(((RUN / 'calibration120/results/target_wis_inference.json')).read_text())
    training=relocated_json_loads(((RUN / 'results/training_summary.json')).read_text())
    assert sha(CFG['target_path'])==sha((RUN / 'inputs')/TARGET_FILENAME)==CFG['target_sha256']
    assert result['median']==relocated_json_loads(((RUN / 'results/target_inference.json')).read_text())['median']
    assert abs(result['median']**2-result['wis_calibrated_lo95']*result['wis_calibrated_hi95'])<1e-9
    for name in ['results/generation_manifest.json','calibration120/results/generation_manifest.json']:
        for record in relocated_json_loads((RUN/name).read_text())['records']:
            assert sha(RUN/record['path'])==record['sha256']
    ref=CFG['historical_reference']
    assert sha(ref['checkpoint'])==ref['checkpoint_sha256']
    verification=dict(status='passed',n_fit=N_FIT,n_selection=N_VAL,n_calibration=N_CAL,n_unique_seed_keys=N_ENCODER+N_CAL,
        all_simulations_generated_fresh=False,all_used_simulations_reused_unchanged=True,input_code_cache_encoder_head_and_calibrator_hashes_pass=True,
        encoder_cpu_mps_reload_verified=True,calibration_disjoint_from_fitting_and_selection=True,
        target_unchanged=True,original_checkpoint_unchanged=True,median_unchanged_by_calibration=True,
        torch_version=torch.__version__,numpy_version=np.__version__,pyg_version=torch_geometric.__version__,
        independent_test_results=False,temperature_multiplier=1.0)
    write_json((RUN / 'results/final_validation.json'),verification)
    write_json((RUN / 'results/comparison_with_historical.json'),dict(reference=ref,new_median=result['median'],
        relative_median_difference_percent=100*(result['median']/ref['median']-1),
        interpretation='Saved simulations reused unchanged; grid restricted to 21 values and validation to 30 per value; new encoder selection and WIS refit.'))
    report=(f"Fig.5a r={CFG['target_r']} target ID{CFG['target_id']}: fresh simulation and encoder training\n\n"
        f"Fixed grid: {sorted(CFG['grid_r'])}\n"
        f"{N_FIT} fitting, {N_VAL} checkpoint selection, {N_CAL} separate calibration outbreaks.\n"
        f"All used simulations reused unchanged from the archived source; no new simulation; r=0.01 excluded.\n"
        f"Maximum epochs: {CFG['training']['max_epochs']}; early-stopping patience: {CFG['training']['patience']}.\n"
        f"Completed epochs: {training['epochs_completed']}; selected epoch: {training['selected_epoch']}.\n"
        f"Validation log-r MSE: {training['validation_log_r_mse']:.10f}.\n"
        f"Training epoch time: {training['training_epoch_seconds_total']/60:.2f} minutes.\n\n"
        f"Inferred median: {result['median']:.10f}.\n"
        f"Raw 95% interval: [{result['raw_lo95']:.10f}, {result['raw_hi95']:.10f}].\n"
        f"WIS-calibrated 95% interval, T=1: [{result['wis_calibrated_lo95']:.10f}, {result['wis_calibrated_hi95']:.10f}].\n"
        f"True r covered after calibration: {result['target_truth_in_interval95']}.\n"
        f"WIS calibrator: {result['chosen_calibrator']}; median and encoder fixed.\n"
        f"Calibration-selection CV WIS: {result['cv_mean_wis_log_r']:.10f}; CV coverage95: {result['cv_coverage95']:.6f}.\n"
        f"CV scores are selection diagnostics, not independent test performance.\n"
        f"Historical median: {ref['median']}; historical checkpoint preserved.\n")
    ((RUN / 'results/REPORT.txt')).write_text(report)
    status('complete',training=training,target_inference=result,verification=verification)
    print('COMPLETE: '+json.dumps(dict(training=training,target=result)),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', required=True, choices=CONTEXTS)
    parser.add_argument('--stage',default='check',choices=['check','all','train','infer','calibrate','finish'])
    args=parser.parse_args()
    configure(args.context)
    if args.stage == 'check':
        check_saved()
        return
    stages=dict(train=train,infer=infer,calibrate=calibrate,finish=finish)
    try:
        for name,action in stages.items():
            if args.stage in ['all',name]:action()
    except Exception as exc:
        status('failed',error=repr(exc));raise

if __name__=='__main__':main()
