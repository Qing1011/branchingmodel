"""Authoritative six-arm SI empirical sensitivity sources; wide-prior models only."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import csv,json
ROOT=PACKAGE_ROOT
BASE=(PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201')
PRIMARY=(PACKAGE_ROOT / 'data/analyses/realworld_wis/manuscript_20261201')
TR=(PACKAGE_ROOT / 'codes/empirical')
T7=external_path('/Volumes/T7/Branching_data/real_simulation')
MOBILITY=external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt')
CLUSTER_HOME=str(external_path('/insomnia001/home/qy2290/branching_Rtx/real_simulation/training_rebuild_2'))
CLUSTER_DATA=str(external_path('/insomnia001/depts/msph/users/qy2290/two_phase_sim'))
GROUPS={'x2271':dict(scale=.2271,seeds=4158,calibration_seed=500000000,test_seed=600000000),
        'x2384':dict(scale=.2384,seeds=4365,calibration_seed=510000000,test_seed=610000000),
        'x2458':dict(scale=.2458,seeds=4501,calibration_seed=520000000,test_seed=620000000)}
TAGS={12626480:'jhu56_seedc_x2271_m10_tau0_flat_ixreport_r20',
      12806937:'jhu56_seedc_x2271_m10_tau0_a008_013_ixreport_r20',
      12806938:'jhu56_seedc_x2271_m10_tau0_a006_0125_ixreport_r20',
      12570262:'jhu56_seedc_x2348_m10_tau0_a006_0125_ixreport_r20',
      12818786:'jhu56_seedc_x2384_m10_tau0_a006_0125_ixreport_r20',
      12626485:'jhu56_seedc_x2458_m10_tau0_a006_0125_ixreport_r20'}
JOBS={}
for x in relocated_dict_reader(((PACKAGE_ROOT / 'data/baseline/results/empirical/table_s3.csv')).open()):
 job=int(x['job']);tag=TAGS[job]
 JOBS[job]=dict(job=job,tag=tag,checkpoint_name=f'det_tv_{tag}.pt',seeds=int(x['seeds']),
  alpha_pre=float(x['alpha_pre']),alpha_post=float(x['alpha_post']),primary=x['primary']=='True',
  group=tag.split('seedc_')[1].split('_')[0],original=x)


def checkpoint(arm):
 name=arm['checkpoint_name']
 if arm['primary']:return (PACKAGE_ROOT / 'data/baseline/checkpoints/empirical')/name
 cache=(PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/sources/checkpoints')/name
 return cache if cache.exists() else external_path('/Volumes/T7/Branching_data/real_simulation/training_rebuild_2/models')/name


def historical(group):
 name=f'sim_out_seedc_{group}_m10_tau0_r20'
 cache=(PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/sources/datasets')/name
 return cache if cache.exists() else external_path('/Volumes/T7/Branching_data/real_simulation/two_phase_sim')/name


def group_run(group):return (PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/simulation_groups')/group


def arm_run(job):return (PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/arms')/str(job)


def recovery_manifest():
 files=[]
 for arm in JOBS.values():
  if arm['primary']:continue
  files.append(dict(kind='checkpoint',job=arm['job'],remote=f"{CLUSTER_HOME}/models/{arm['checkpoint_name']}",
   local=str((PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/sources/checkpoints')/arm['checkpoint_name'])))
 for group in GROUPS:
  name=f'sim_out_seedc_{group}_m10_tau0_r20'
  for rel in ['simulation_real_jhu56_train.pt','jhu56_train/dgp_config.json','jhu56_train/labels.csv',
              'jhu56_train/NewInf_0.npy.gz','jhu56_train/NewInf_1.npy.gz','jhu56_train/NewInf_6299.npy.gz']:
   files.append(dict(kind='original_training_source',group=group,remote=f'{CLUSTER_DATA}/{name}/{rel}',
                     local=str((PACKAGE_ROOT / 'data/analyses/realworld_wis/si_sensitivity_20261201/sources/datasets')/name/rel)))
 return dict(host='qy2290@insomnia.rcs.columbia.edu',files=files,
  mobility_verification=dict(remote=[f'{CLUSTER_DATA}/sim_out_seedc_{g}_m10_tau0_r20/A_t_jhu56.pt' for g in GROUPS],local=str(external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt'))),
  note='Recover original wide-prior checkpoints and matching training sources. No narrow-prior or retrained substitute is accepted.')
