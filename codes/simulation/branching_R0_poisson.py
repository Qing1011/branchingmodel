import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import numpy as np
# import matplotlib.pyplot as plt
from scipy.io import loadmat, savemat
import pandas as pd
import scipy.special as SS
import scipy.stats as SSA
import copy
import random
import math
from branching_v_tx_poisson import *
import sys
# from sklearn.model_selection import ParameterGrid
import gzip
import os


def check_file_exists(filename):
    """Check if the file exists.
    if exist return False, do not run the program else return True, run the program
    """
    try:
        f = open(filename, 'r')
        f.close()
        return False
    except FileNotFoundError:
        return True


def main():
    s = sys.argv[1]
    s = int(s)  # parameter index
    es_idx = int(sys.argv[2])  # ensemble index
    R0 = float(sys.argv[3])
    my_seed = float(sys.argv[4])  # random seed for this run
    # load data
    WN = np.loadtxt('W_avg.csv')
    pop = np.loadtxt('pop_new.csv')
    num_fips = len(pop)
    T = 60
    # set parameters
    # r_list = np.array([20, 10, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.025, 5., 2.5  , 13.333,  3.333,  1.333,  0.667,  0.286,  0.133, 0.067,  0.033, 0.37, 7.4])
    lam_list = np.array([40, 10, 5])
    # time-varying Rtx
    # Rtx = np.loadtxt('Rtx_synthetic.csv')
    # Rtx = np.loadtxt('Rt_array_r-0.06.csv')
    # Rtx = np.loadtxt('Rt_array_r-{}_rr.csv'.format(r_observed))
    # fixed Rtx
    Rtx = np.full((T,num_fips), R0)
    #### check the saving file part wether is is consistent with the r_observed
    lam = lam_list[s]
    # Ptx = r/(Rtx+r)
    # num_ens = 100 ##300 ###500 intially when R0 gets larger, we need fewer ensemble members, std is smaller

    # pathogen characteristics
    Z = 3  # latent period
    Zb = 1  # scale parameter for Z
    D = 5  # infectious period
    Db = 1  # scale parameter for b
    alpha = 0.1  # reporting rate 10%

    # initialize variables
    # seeding
    l0 = 1859-1  # start with New York County NY in python -1, in matlab is 1859
    i0 = my_seed  # the starting t=0, in matlab it is 1
    # l1 = 228  # Santa Clara County in the state of California
    # i1 = 50  
    # l2 = 1229 # Suffolk County in the state of Massachusetts 
    # i2 = 20  
    # l3 = 2969  # King County in the state of Washington
    # i3 = 20 
    # location_ls = [l0, l1, l2, l3]
    # seed_ls = [i0, i1, i2, i3] 
    location_ls = [l0]
    seed_ls = [i0] 

    E_NewInf = np.zeros((num_fips, T))
    E_TotInf = np.zeros((num_fips, T))

    ss = np.random.SeedSequence(es_idx)
    E_NewInf_i, E_TotInf_i = superspreading_T_Loc_varrying_poisson(
        T, num_fips, (location_ls, seed_ls), (R0, lam), pop, (Z, Zb, D, Db), WN, ss)
    E_NewInf[:, :] = E_NewInf_i[:, :T]
    E_TotInf[:, :] = E_TotInf_i[:, :T]
    # save_dir = '/rds/general/user/qy1815/ephemeral/Rtx/branching_r-{}/' .format(np.round(r, 3))
    cluster_folder = str((PACKAGE_ROOT / 'generated/simulation/R0-{}_seed-{}_poisson/')).format(R0, int(my_seed))
    # save_dir = 'branching_r-{}/' .format(np.round(r, 3))
    save_dir = cluster_folder + 'branching_R0-{}_lam-{}/' .format(R0,np.round(lam, 3))
    print("Saving to:", save_dir, flush=True)
    os.makedirs(save_dir, exist_ok=True)

    f = gzip.GzipFile(
        save_dir+"NewInf_lam-{}_{}.npy.gz" .format(np.round(lam, 3), es_idx), "w")
    # np.save(file=f, arr=E_NewInf*reporting_rates)
    np.save(file=f, arr=E_NewInf)
    f.close()


if __name__ == "__main__":
    main()
