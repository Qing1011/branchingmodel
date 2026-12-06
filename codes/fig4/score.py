"""Score frozen calibrators on the new 200 test outbreaks per condition."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import csv
import hashlib
import io
import json
from statistics import NormalDist
import sys
import time
import numpy as np
import torch
from torch_geometric.data import Data

from prepare import BASELINE, OUT, features, GNNDet
from calibrate import LEVELS, ScaleNet, predict_scale, wis_numpy
from simulator import R_VALUES, R0_VALUES, MASTER_SEED
from io_utils import write_bytes, write_json

PROJECT = OUT.parents[1]
sys.path.insert(0, str(PROJECT / 'communications medicine review_R2/fig4_calibration_baseline'))
from plot_fig4_calibration import wilson


def write_csv(path, rows):
    handle = io.StringIO(newline='')
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    write_bytes(path, handle.getvalue().encode())


def main():
    torch.set_num_threads(4)
    freeze_path = OUT / 'results/calibration_freeze.json'
    freeze = relocated_json_loads(freeze_path.read_text())
    for name, digest in freeze['files'].items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((OUT / 'results/calibration_development.json').read_bytes()).hexdigest() == freeze['development_summary_sha256']
    manifest = relocated_json_loads((OUT / 'results/simulation_manifest.json').read_text())
    assert manifest['complete'] and manifest['total_outbreaks'] == 12600
    hashes = {record['file']: record['sha256'] for record in manifest['results']}
    template = torch.load(OUT / 'data/graph_template.pt', weights_only=True)
    predictions, coverage, summary = [], [], []
    methods = ('original_temperature60', 'temperature120', 'wis120')
    z95 = NormalDist().inv_cdf(.975)
    for r0_index, r0 in enumerate(R0_VALUES):
        start = time.time()
        frozen = np.load(OUT / f'data/frozen_R0-{r0}.npz')
        development = relocated_json_loads((OUT / f'results/calibrators/wis_R0-{r0}.json').read_text())
        metadata = development['final_fit']
        scale_model = ScaleNet(metadata['n_inputs'], metadata['initial_sd'], metadata['adaptive']).double()
        scale_model.load_state_dict(torch.load(OUT / f'results/calibrators/wis_R0-{r0}.pt', weights_only=True))
        model = GNNDet(49, 128)
        model.load_state_dict(torch.load(BASELINE / f'checkpoints/fig4/det_R0-{r0}.pt', map_location='cpu', weights_only=True))
        original_temperature = relocated_json_loads((BASELINE / f'results/fig4/fig4_R0-{r0}_head.json').read_text())['T']
        for r_index, r in enumerate(R_VALUES):
            path = OUT / f'data/test_R0-{r0}_r-{r}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[str(path.relative_to(OUT))]
            with np.load(path) as sample:
                counts = sample['counts']
                assert counts.shape == (200, 3142, 60) and counts.dtype == np.uint32
                assert np.array_equal(sample['realization'], np.arange(200))
                assert np.array_equal(sample['seed_namespace'], [MASTER_SEED, 1, r0_index, r_index])
            graphs = [Data(x=torch.from_numpy(np.log1p(a[:, 10:59].astype(np.float32))), **template) for a in counts]
            f = features(model, graphs, 'cpu')
            phi = np.column_stack([(f - frozen['center']) / frozen['scale'], np.ones(len(f))])
            mu = phi @ frozen['m']
            epi = np.einsum('ij,jk,ik->i', phi, frozen['ainv'], phi)
            variance = 1 / float(frozen['beta']) + epi
            scales = dict(original_temperature60=original_temperature * np.sqrt(variance),
                          temperature120=development['temperature120'] * np.sqrt(variance),
                          wis120=predict_scale(scale_model, metadata, f, mu, epi))
            y = np.full(200, np.log(r))
            for method, sd in scales.items():
                assert np.all(np.isfinite(sd)) and np.all(sd > 0)
                wis = wis_numpy(y, mu, sd)
                for k in range(200):
                    predictions.append(dict(method=method, R0=r0, true_r=r, realization=k,
                                            mu=float(mu[k]), sd=float(sd[k]), epistemic_variance=float(epi[k]),
                                            r_hat=float(np.exp(mu[k])), lo95=float(np.exp(mu[k]-z95*sd[k])),
                                            hi95=float(np.exp(mu[k]+z95*sd[k])),
                                            covers95=int(abs(y[k]-mu[k]) <= z95*sd[k]), wis_logr=float(wis[k])))
                previous = -1
                for q in LEVELS:
                    z = NormalDist().inv_cdf((1 + q) / 2)
                    covered = int(np.sum(abs(y - mu) <= z * sd))
                    assert covered >= previous
                    previous = covered
                    lo, hi = wilson(covered, 200)
                    coverage.append(dict(method=method, R0=r0, true_r=r, nominal_coverage=float(q),
                                         n=200, covered=covered, empirical_coverage=covered / 200,
                                         wilson95_lower=lo, wilson95_upper=hi))
            print(f'Scored R0={r0} r={r}: 200 outbreaks; {time.time()-start:.1f}s cumulative', flush=True)
        for method in methods:
            group = [row for row in predictions if row['method'] == method and row['R0'] == r0]
            summary.append(dict(method=method, R0=r0, n=len(group),
                                coverage95=float(np.mean([x['covers95'] for x in group])),
                                mean_wis_logr=float(np.mean([x['wis_logr'] for x in group])),
                                rmse_logr=float(np.sqrt(np.mean([(x['mu']-np.log(x['true_r']))**2 for x in group]))),
                                mean_interval95_width_logr=float(np.mean([2*z95*x['sd'] for x in group]))))
        write_csv(OUT / 'results/test_predictions.csv', predictions)
        write_csv(OUT / 'results/test_coverage.csv', coverage)
        write_csv(OUT / 'results/test_summary.csv', summary)
    assert len(predictions) == 37800 and len(coverage) == 2079
    for group_start in range(0, len(predictions), 600):
        group = predictions[group_start:group_start + 600]
        for k in range(200):
            assert group[k]['mu'] == group[200+k]['mu'] == group[400+k]['mu']
    report = dict(test_outbreaks=12600, predictions=len(predictions), methods=methods,
                  coverage_rows=len(coverage), outbreaks_per_condition=200,
                  new_test_data_used_for_calibration=False, identical_medians_across_methods=True,
                  all_intervals_nested=True, all_test_counts_and_seed_namespaces_checked=True,
                  calibration_freeze_sha256=hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
                  summary=summary)
    write_json(OUT / 'results/test_evaluation.json', report)


if __name__ == '__main__':
    main()
