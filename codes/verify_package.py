"""Validate package checksums, Python syntax, notebook structure and saved figure numbers."""
from pathlib import Path
import argparse,ast,csv,hashlib,json,sys
from package_paths import ROOT,DATA

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def verify(numerical=False,originals=False):
    report={};inventory=DATA/'manifests/package_inventory.csv'
    with inventory.open() as f:records=list(csv.DictReader(f))
    errors=[r['path'] for r in records if not (ROOT/r['path']).is_file() or sha(ROOT/r['path'])!=r['sha256']]
    if errors:raise AssertionError({'checksum_mismatch':errors})
    report['files_verified']=len(records)
    py=list((ROOT/'codes').rglob('*.py'))
    for p in py:ast.parse(p.read_text(),filename=str(p))
    report['python_files_parse']=len(py)
    notebooks=list((ROOT/'notebook').glob('*.ipynb'))
    for p in notebooks:
        n=json.loads(p.read_text());assert n['nbformat']==4
        for c in n['cells']:
            if c['cell_type']=='code':assert c['outputs']==[] and c['execution_count'] is None;ast.parse(''.join(c['source']))
    report['clean_notebooks']=len(notebooks)
    if originals:
        with (DATA/'manifests/sources/code_provenance.csv').open() as f:code=list(csv.DictReader(f))
        differences=[r['source'] for r in code if not Path(r['source']).is_file() or sha(Path(r['source']))!=r['original_sha256']]
        report['original_source_code_hashes_unchanged']=not differences
        if differences:raise AssertionError({'original_sources_changed_since_snapshot':differences})
    if numerical:
        import numpy as np
        import pandas as pd
        from statistics import NormalDist
        z=NormalDist().inv_cdf(.975)
        f4=pd.read_csv(DATA/'source_data/Fig4/all_WIS_predictions.csv');assert len(f4)==12600
        np.testing.assert_allclose(f4.r_hat,np.exp(f4.mu),rtol=1e-12)
        np.testing.assert_allclose(f4.lo95,np.exp(f4.mu-z*f4.sd),rtol=1e-12)
        np.testing.assert_allclose(f4.hi95,np.exp(f4.mu+z*f4.sd),rtol=1e-12)
        assert f4.groupby(['R0','true_r']).size().eq(200).all();assert f4.displayed_in_main_Fig4.sum()==3780
        for panel in 'ab':
            t=pd.read_csv(DATA/f'source_data/Fig5{panel}/predictions_median_and_95_intervals.csv');assert len(t)==7
            assert ((0<t.lo95)&(t.lo95<=t['median'])&(t['median']<=t.hi95)).all()
        h=pd.read_csv(DATA/'source_data/Fig3/highlighted_realization_ids.csv');assert h.highlighted_realization_id.tolist()==[141,141,258,91]
        for fig in ['S1','S2']:
            t=pd.read_csv(DATA/f'si_spatial/{fig}_trajectories.csv');assert t.groupby(['condition','realization_id']).size().eq(60).all()
            assert t.groupby('condition').realization_id.nunique().eq(300).all()
        frozen=json.loads((DATA/'analyses/realworld_wis/manuscript_20261201/head/frozen_head.json').read_text())
        for name,digest in frozen['sources']['feature_code'].items():assert sha(ROOT/f'codes/empirical/{name}.py')==digest
        from replay_empirical import replay
        r=replay();assert len(r)==18
        report.update(fixed_R0_predictions=12600,Fig4_displayed=3780,Fig5_targets=14,SI_spatial_outbreaks=2100,empirical_contexts_replayed=6,frozen_feature_code_identity='matched')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--numerical',action='store_true');p.add_argument('--check-originals',action='store_true');a=p.parse_args();r=verify(a.numerical,a.check_originals)
    out=ROOT/'generated/package_validation.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
