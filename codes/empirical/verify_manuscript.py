#!/usr/bin/env python3
"""Verify the manuscript checkpoint and reconstructed predictor before WIS fitting.

The original cluster result used CUDA/bfloat16; the local reconstruction uses
MPS with bfloat16 autocast. A 5% relative median tolerance is specified before checking the real
record, solely as a reproduction guard. No parameter is adjusted to the record.
"""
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
import torch
import prepare_manuscript as P
sys.path.insert(0, str(P.TR))
import eval_two_phase as E


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    P.configure()
    torch.set_num_threads(4)
    head_path=run/'head/frozen_head.json'
    h=relocated_json_loads(head_path.read_text())
    precision=dict(device='mps',amp=True,torch_version=str(torch.__version__),
                   numpy_version=str(np.__version__),torch_threads=4)
    head,pid=E.WW.read_head(head_path,P.CHECKPOINT,P.MOBILITY,precision)
    cfg=head['config']
    assert cfg['r_prior']['r_hi']==20 and cfg['r_prior2']['r_hi']==20
    assert cfg['alpha_pre']==.06 and cfg['alpha_post']==.125 and cfg['alpha_fixed']==.12
    assert cfg['alpha_index']=='report' and cfg['T']==56 and cfg['tau']==21
    ck=torch.load(P.CHECKPOINT,map_location='cpu',weights_only=False)
    model=E.TVGNNDet(**{k:cfg[k] for k in ('h1','h2','h3','dropout','agg','gcn_normalize',
                'add_self_loops','post_norm','time_split','feat_dim','out_dim')}).to('mps')
    model.load_state_dict(ck['model_state']);model.eval()
    A=torch.load(P.MOBILITY,map_location='cpu',weights_only=False).to('mps')
    real=P.IL.load_all(T_window=56)
    obs=real['obs']
    assert obs.sum()==741484 and (obs.sum(1)>0).sum()==2730
    xr=torch.log1p(torch.from_numpy(obs.astype(np.float32))/.12).to('mps')
    with torch.no_grad(),torch.autocast('mps',dtype=torch.bfloat16):
        F=model.features([xr],A).float().cpu().numpy()
    bundle=E.WW.make_bundle(F,None,E.W.outbreak_ids(obs[None,...]),head,pid,'real_reference')
    med=np.exp(bundle['mu'][0])
    baseline_path=P.ROOT/'branchingmodel-baseline/results/empirical/headline.json'
    original=relocated_json_loads(baseline_path.read_text())
    expected=np.array([original['real'][key]['median'] for key in E.NAMES])
    relative=med/expected-1
    passed=bool(np.max(abs(relative))<=.05)
    report=dict(passed=passed,criterion='Both medians within 5% of original CUDA/bfloat16 results; no target-based parameter adjustment',
        predictor_id=pid,head_sha256=E.W.sha256(head_path),baseline_source=E.WW.source(baseline_path),
        manuscript_checkpoint=E.WW.source(P.CHECKPOINT),original_cluster_job=12570262,
        original_medians=expected.tolist(),reconstructed_medians=med.tolist(),relative_difference=relative.tolist(),
        reconstructed_ratio=float(med[1]/med[0]),original_ratio=original['real']['ratio']['median'],
        original_precision=original['run'],reconstructed_precision=precision,
        real_input=dict(cases=float(obs.sum()),counties=int((obs.sum(1)>0).sum()),
                        normalization='scalar',alpha=.12,window_start=real['window_start']),
        note='This is a local reconstruction of the original Bayesian head, not bitwise reproduction of archived CUDA predictions. WIS will preserve this frozen predictor exactly.')
    E.W.write_json(run/'manuscript_predictor_check.json',report)
    E.W.save_bundle(run/'head/real_reference.npz',bundle)
    E.W.write_json(run/'observation_seed_allocation.json',dict(training=1234,calibration=head['observation_protocol']['fresh_feature_seed'],
        independent_test=head['observation_protocol']['fresh_feature_seed']+1,recorded_before_calibration_and_test_prediction=True))
    print(json.dumps(report,indent=2),flush=True)
    if not passed: raise ValueError('Manuscript predictor check failed; investigate before fitting WIS')


if __name__=='__main__':main()
