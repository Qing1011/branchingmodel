"""Replay current joint-WIS empirical inferences from frozen feature bundles."""
from pathlib import Path
import sys,json,csv,argparse
import numpy as np
from package_paths import ROOT,DATA
sys.path.insert(0,str(ROOT/'codes/empirical'))
import joint_wis as W

def replay():
    base=DATA/'analyses/realworld_wis';runs=[('primary',base/'manuscript_20261201','real/real.npz')]
    fresh=base/'si_sensitivity_20261201/fresh_head_refit_20261202'
    for arm in sorted((fresh/'arms').iterdir()):
        matches=list(arm.rglob('real.npz'))
        if matches:runs.append((arm.name,arm,matches[0].relative_to(arm).as_posix()))
    rows=[]
    for name,run,bundlepath in runs:
        cal=W.load_calibrator(run/'calibrator.json');b=W.load_bundle(run/bundlepath);W.check_application(cal,b)
        mu,cov=W.predict(cal['scale_model'],b['features'],b['mu'],b['epistemic_cov']);summary=W.prediction_summary(mu,cov)
        for j,label in enumerate(['r_pre','r_post','post_pre_ratio']):
            rows.append(dict(context=name,parameter=label,median=summary['median'][0][j],lower95=summary['lower95'][0][j],upper95=summary['upper95'][0][j],p_post_gt_pre=summary['p_post_gt_pre'][0]))
        if name=='primary':
            saved=json.loads((run/'real/empirical_wis_real.json').read_text())['real']['joint_wis']
            for key in ['median','lower95','upper95','mu_log','covariance_log']:np.testing.assert_allclose(summary[key],saved[key],rtol=1e-11,atol=1e-12)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'generated/empirical_replay.csv');a=p.parse_args();rows=replay();a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Replayed {len(rows)//3} current joint-WIS contexts: {a.out}')
if __name__=='__main__':main()
