"""Distribution checks for count sampling against the individual reference."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.stats import ks_2samp

from simulator import Simulator, delay_probabilities, offspring_histogram, sample_offspring

OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
PROJECT = PACKAGE_ROOT
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/simulation')))
from branching_v_tx import superspreading_T_Loc_varrying


def main():
    start = time.time()
    rng = np.random.default_rng(2026111237)
    delay = rng.gamma(3, 1, 1_000_000) + rng.random(1_000_000) * rng.gamma(5, 1, 1_000_000)
    observed = np.array([(delay <= k).mean() for k in range(1, 61)])
    difference = float(np.max(np.abs(observed - np.cumsum(delay_probabilities()))))
    assert difference < .002
    moments = []
    for r, r0, susceptible in ((.025, 5.5, .73), (.5, 2.5, .29), (20., 1.5, .97)):
        ks, probabilities, tail = offspring_histogram(r, r0)
        values = np.rint(ks * susceptible)
        mean = 5000 * (values @ probabilities[:-1])
        variance = 5000 * (values ** 2 @ probabilities[:-1] - (mean / 5000) ** 2)
        samples = np.array([sample_offspring(5000, susceptible, r, r0, rng) for _ in range(2000)])
        z = float((samples.mean() - mean) / np.sqrt(variance / len(samples)))
        relative_variance = float(samples.var(ddof=1) / variance)
        assert abs(z) < 6 and .8 < relative_variance < 1.2
        moments.append(dict(r=r, R0=r0, susceptibility=susceptible, mean_z=z,
                            variance_ratio=relative_variance, explicit_tail_probability=tail))
    w = np.array([[.9, .1], [.1, .9]])
    pop = np.array([300., 400.])
    sim = Simulator(w, pop, horizon=16, initial_count=8, initial_county=0)
    reference, aggregate = [], []
    for i in range(1500):
        np.random.seed(20261112 + i)
        a, _ = superspreading_T_Loc_varrying(
            16, 2, ([0], [8]), (.3, np.full((16, 2), .3 / (1.8 + .3))),
            pop, (3, 1, 5, 1), w, np.random.SeedSequence([20261112, i]))
        b = sim.run(.3, 1.8, np.random.SeedSequence([20261112, 9999, i]))
        reference.append(a.sum(0)); aggregate.append(b.sum(0))
    reference, aggregate = np.array(reference), np.array(aggregate)
    checks = []
    for end in (6, 11, 16):
        a, b = reference[:, :end].sum(1), aggregate[:, :end].sum(1)
        z = float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / len(a)))
        ks = ks_2samp(a, b)
        assert abs(z) < 6 and ks.pvalue > .001
        checks.append(dict(day=end-1, reference_mean=float(a.mean()), aggregate_mean=float(b.mean()),
                           mean_difference_z=z, ks_pvalue=float(ks.pvalue)))
    # Every test realization has a stable, independent seed tuple; reruns agree.
    seed = [20261112, 10, 20]
    assert np.array_equal(sim.run(.3, 1.8, seed), sim.run(.3, 1.8, seed))
    report = dict(delay_cdf_max_error_1million=difference, offspring_moment_checks=moments,
                  reference_comparison_replicates_per_sampler=1500, reference_distribution_checks=checks,
                  deterministic_rerun=True, elapsed_seconds=time.time()-start,
                  equivalence_basis="Exact Erlang-mixture delay and multinomial aggregation of independent offspring routes; unbounded NB tail retained",
                  all_passed=True)
    ((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/simulator_validation.json')).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
