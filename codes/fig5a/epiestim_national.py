"""EpiEstim parametric-SI posterior in Python, checked against archived R output.

Implements mrc-ide/EpiEstim discr_si, overall_infectivity and Gamma-Poisson
posterior: SI mean 5.5, SD 2.5; prior mean/SD 5; seven-day windows starting
at day 2. Daily Rt averages all window medians covering that day; day 1
copies day 2, as in the project's archived epiestim_infer.R.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import numpy as np
from scipy.stats import gamma


def infer_rt(incidence):
    incidence=np.asarray(incidence,dtype=float)
    n=len(incidence);k=np.arange(n,dtype=float)
    a=((5.5-1)/2.5)**2;b=2.5**2/(5.5-1)
    cdf=lambda x,s: gamma.cdf(x,a=s,scale=b)
    weights=(k*cdf(k,a)+(k-2)*cdf(k-2,a)-2*(k-1)*cdf(k-1,a)
             +a*b*(2*cdf(k-1,a+1)-cdf(k-2,a+1)-cdf(k,a+1)))
    weights=np.maximum(weights,0);weights/=weights.sum()
    infectiousness=np.convolve(incidence,weights)[:n]
    total=np.zeros(n);number=np.zeros(n)
    medians=[]
    for start in range(1,n-7+1):
        end=start+7
        shape=1+incidence[start:end].sum()
        rate=.2+infectiousness[start:end].sum()
        median=gamma.ppf(.5,a=shape,scale=1/rate)
        total[start:end]+=median;number[start:end]+=1
        medians.append(median)
    rt=np.divide(total,number,out=np.full(n,np.nan),where=number>0)
    rt[0]=rt[1]
    assert np.all(np.isfinite(rt)) and np.all(rt>0)
    return rt,np.array(medians),weights
