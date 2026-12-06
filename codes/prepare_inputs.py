"""Prepare lossless local inputs and show environment values for full empirical workflows."""
from pathlib import Path
import argparse,gzip,json,os,shutil
from package_paths import ROOT,DATA,external_path,mobility_csv

def prepare():
    for name in ['EstimatedDailyInfection.csv','time_series_covid19_confirmed_US.csv']:
        output=DATA/'common'/name
        if not output.exists():
            with gzip.open(str(output)+'.gz','rb') as src,output.open('wb') as dst:shutil.copyfileobj(src,dst)
    env=dict(PEI_ROOT=str(DATA/'empirical_inputs'),PEI_DATA=str(DATA/'common'),PEI_WINDOW_START='2020-02-23',A_T_PT=str(external_path('/Volumes/T7/Branching_data/real_simulation/mobility_rebuild/A_t_rebuilt_2020-02-23_56d.pt')))
    return env

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--static-mobility-csv',action='store_true');a=p.parse_args()
    env=prepare()
    if a.static_mobility_csv:env['STATIC_MOBILITY_CSV']=str(mobility_csv())
    out=ROOT/'generated/prepared_environment.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(env,indent=2)+'\n')
    print(json.dumps(env,indent=2));print('External mobility is read through A_T_PT; no external files are modified.')
if __name__=='__main__':main()
