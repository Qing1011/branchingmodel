"""Export compact SI spatial results from saved ensembles; never regenerate outbreaks."""
from pathlib import Path
import sys,csv,gzip,hashlib,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from package_paths import DATA,external_path

def export():
    out=DATA/'si_spatial';out.mkdir(exist_ok=True)
    population=np.loadtxt(DATA/'common/pop_new.csv').reshape(-1)
    records=[]
    for fig,values in [('S1',[20.,1.,.1,.025]),('S2',[5,10,40])]:
        rows=[];selected=[];maps=[]
        for value in values:
            if fig=='S1':
                r=f'{value}'; folder=external_path('/Volumes/T7/Branching_data/branching_R0/R0_seed-100')/f'branching_R0-5.5_r-{r}'
                paths=[folder/f'NewInf_R0-5.5_r-{r}_{i}.npy.gz' for i in range(1,301)]
            else:
                folder=external_path('/Volumes/T7/Branching_data/branching_R0/R0-2.5_seed-100_poisson')/f'branching_R0-2.5_lam-{value}'
                paths=[folder/f'NewInf_lam-{value}_{i}.npy.gz' for i in range(300)]
            trajectories=[];last=[];offset=1 if fig=='S1' else 0
            for i,path in enumerate(paths,offset):
                with gzip.open(path,'rb') as f:counts=np.load(f)
                if counts.shape!=(3142,60):raise ValueError((path,counts.shape))
                trajectories.append((counts/population[:,None]*100000>10).sum(0))
                last.append(counts[:,-1]);records.append(dict(figure=fig,condition=value,realization_id=i,path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            a=np.asarray(trajectories)
            if fig=='S1': index=int(np.argsort(a[:,-1])[149]);method='lower_median_rank_day60_index149'
            else:
                index=int(np.argmin(np.abs(a[:,None,:]-a[None,:,:]).sum((1,2))));method='L1_medoid_first_argmin'
            selected.append(dict(condition=value,realization_id=index+offset,selection_method=method))
            for rep,y in enumerate(a,offset):
                rows.extend(dict(condition=value,realization_id=rep,day_index=d,infected_counties=int(v),highlighted=int(rep==index+offset)) for d,v in enumerate(y))
            maps.extend(dict(condition=value,realization_id=index+offset,county_index=j,daily_new_infections=int(v)) for j,v in enumerate(last[index]))
        for stem,data in [('trajectories',rows),('selection',selected),('map_values',maps)]:
            with (out/f'{fig}_{stem}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    with (DATA/'manifests/sources/SI_spatial_raw_inputs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(f'Exported SI spatial data from {len(records)} saved outbreaks.')

if __name__=='__main__':export()
