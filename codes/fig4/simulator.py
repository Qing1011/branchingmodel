"""Count-based sampler of the original fixed-R0 individual branching law.

For each infector: K~NB(r,r/(r+R0)); round(K*susceptible_fraction)
offspring; independent destination W[:,origin]; delay ceil(Gamma(3,1)
+ Uniform(0,1)*Gamma(5,1)). Susceptibility is evaluated at the origin.

The delay is exactly an equal mixture of Erlang(4..7,1): the density of
U*Gamma(5,1) is an equal mixture of Erlang(1..4,1). Multinomial count
sampling therefore replaces individual delays and routes without changing
their joint distribution. Large NB samples are represented by a multinomial
histogram; its unbounded tail is sampled explicitly, never discarded.
Realizations differ from the original RNG stream; the stochastic law is retained.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from functools import lru_cache
import numpy as np
from scipy.special import gammainc
from scipy.stats import nbinom

T = 60
MASTER_SEED = 202611120739
R_VALUES = (.025, .033, .05, .067, .1, .133, .2, .286, .37, .5,
            .667, 1., 1.333, 2., 2.5, 3.333, 5., 7.4, 10., 13.333, 20.)
R0_VALUES = (1.5, 2.5, 5.5)


def delay_probabilities(horizon=T):
    cdf = sum(gammainc(shape, np.arange(horizon + 1)) for shape in range(4, 8)) / 4
    return np.diff(cdf)


@lru_cache(None)
def offspring_histogram(r, r0):
    p = r / (r + r0)
    upper = int(nbinom.isf(1e-12, r, p))
    ks = np.arange(upper + 1, dtype=np.int64)
    tail = float(nbinom.sf(upper, r, p))
    pmf = nbinom.pmf(ks, r, p)
    pmf *= (1 - tail) / pmf.sum()
    probabilities = np.append(pmf, tail)
    probabilities /= probabilities.sum()
    return ks, probabilities, tail


def sample_offspring(n, susceptible, r, r0, rng):
    if susceptible <= 0 or n == 0:
        return 0
    p = r / (r + r0)
    if susceptible == 1:
        return int(rng.negative_binomial(n * r, p))
    if n < 1024:
        return int(np.rint(rng.negative_binomial(r, p, size=n) * susceptible).sum())
    ks, probabilities, tail = offspring_histogram(r, r0)
    counts = rng.multinomial(n, probabilities)
    total = int(counts[:-1] @ np.rint(ks * susceptible).astype(np.int64))
    if counts[-1]:
        survival = np.maximum(rng.random(counts[-1]) * tail, np.finfo(float).tiny)
        tail_ks = nbinom.isf(survival, r, p)
        total += int(np.rint(tail_ks * susceptible).sum())
    return total


class Simulator:
    def __init__(self, mobility, population, horizon=T, initial_count=100, initial_county=1858):
        self.population = np.asarray(population, dtype=float)
        self.horizon = horizon
        self.initial_count = initial_count
        self.initial_county = initial_county
        delay = delay_probabilities(horizon)
        self.destinations, self.joint = [], []
        assert mobility.shape == (len(population), len(population))
        assert np.allclose(mobility.sum(0), 1, atol=1e-12)
        for origin in range(len(population)):
            destinations = np.flatnonzero(mobility[:, origin] > 0)
            probs = mobility[destinations, origin]
            probs = probs / probs.sum()
            self.destinations.append(destinations)
            self.joint.append(delay[:, None] * probs[None, :])

    def run(self, r, r0, seed):
        rng = np.random.default_rng(seed)
        new = np.zeros((len(self.population), self.horizon), dtype=np.int64)
        new[self.initial_county, 0] = self.initial_count
        cumulative = np.zeros(len(self.population), dtype=np.int64)
        for day in range(self.horizon - 1):
            cumulative += new[:, day]
            susceptible = np.maximum(1 - cumulative / self.population, 0)
            remaining = self.horizon - day - 1
            for origin in np.flatnonzero(new[:, day]):
                total = sample_offspring(int(new[origin, day]), float(susceptible[origin]), r, r0, rng)
                if not total:
                    continue
                probabilities = self.joint[origin][:remaining].ravel()
                probabilities = np.append(probabilities, max(0., 1 - probabilities.sum()))
                probabilities /= probabilities.sum()
                counts = rng.multinomial(total, probabilities)[:-1]
                counts = counts.reshape(remaining, -1)
                new[self.destinations[origin], day + 1:] += counts.T
        return new


def test_seed(r0_index, r_index, realization):
    return np.random.SeedSequence([MASTER_SEED, 1, r0_index, r_index, realization])


def pilot_seed(r0_index, r_index, realization):
    return np.random.SeedSequence([MASTER_SEED, 0, r0_index, r_index, realization])
