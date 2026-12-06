"""Numerical and workflow tests; all epidemics here are synthetic fixtures."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = PACKAGE_ROOT
TR = (PACKAGE_ROOT / 'codes/empirical')
sys.path.insert(0, str((PACKAGE_ROOT / 'codes/empirical')))
sys.path.insert(0, str(external_path('/Users/qing/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/0_branching_model_review/communications medicine review/realworld_data')))
import joint_wis as W
import wis_workflow as WW
import eval_jhu as EV


def bundle(n=90, seed=1, role="calibration"):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 3))
    mu = features[:, :2] * .5
    residual = np.array([[.3, .12], [.12, .6]])
    epi = np.repeat((.03 * residual)[None], n, axis=0)
    # Correlated, heteroscedastic residuals, allowing both candidate families.
    s = (.7 + .3 * np.tanh(features[:, 2]))[:, None]
    y = mu + rng.multivariate_normal([0, 0], residual, n) * s
    return dict(features=features, mu=mu, epistemic_cov=epi, residual_cov=residual,
                temperature_cov=epi+residual, y=y,
                groups=np.array([f"{seed}:{i}" for i in range(n)], dtype="U64"),
                provenance=dict(predictor_id="fixture", role=role,
                                excluded_outbreak_ids=["training:0"]))


class Numerics(unittest.TestCase):
    def test_wis_matches_quantile_scores_and_existing_definition(self):
        rng = np.random.default_rng(3)
        y, mu = rng.normal(size=(2, 100, 3))
        sd = rng.uniform(.05, 3, (100, 3))
        scores = []
        for tau in np.r_[((1-W.LEVELS)/2), .5, ((1+W.LEVELS)/2)]:
            q = mu + sd * __import__("statistics").NormalDist().inv_cdf(float(tau))
            scores.append(2 * ((y < q)-tau) * (q-y))
        np.testing.assert_allclose(W.wis_numpy(y, mu, sd), np.mean(scores, axis=0), atol=2e-15)
        actual = W.wis_torch(*[torch.tensor(x) for x in (y, mu, sd)]).numpy()
        np.testing.assert_allclose(actual, W.wis_numpy(y, mu, sd), atol=2e-15)
        path = (PACKAGE_ROOT / 'codes/fig4/calibrate.py')
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("fig4_reference", path)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        np.testing.assert_allclose(W.wis_numpy(y[:, 0], mu[:, 0], sd[:, 0]),
                                   ref.wis_numpy(y[:, 0], mu[:, 0], sd[:, 0]))

    def test_covariance_keeps_epistemic_and_contrast_matches_joint_samples(self):
        b = bundle()
        spec, _ = W._fit(b["features"], b["mu"], b["epistemic_cov"], b["y"],
                         b["residual_cov"], np.ones(90, dtype=bool), epochs=5)
        mu, cov = W.predict(spec, b["features"], b["mu"], b["epistemic_cov"])
        self.assertTrue(np.array_equal(mu, b["mu"]))
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0))
        residual = cov - b["epistemic_cov"]
        corr = residual[:, 0, 1] / np.sqrt(residual[:, 0, 0] * residual[:, 1, 1])
        np.testing.assert_allclose(corr, spec["correlation"][0][1])
        means, sd = W.project(mu, cov)
        np.testing.assert_allclose(sd[:, 2] ** 2, cov[:, 0, 0]+cov[:, 1, 1]-2*cov[:, 0, 1])
        rng = np.random.default_rng(5)
        draws = rng.multivariate_normal(mu[0], cov[0], size=150000)
        delta = draws[:, 1]-draws[:, 0]
        self.assertAlmostEqual(delta.mean(), means[0, 2], delta=.012)
        self.assertAlmostEqual(delta.std(), sd[0, 2], delta=.01)
        self.assertAlmostEqual((delta > 0).mean(), W.probabilities(mu, cov)[0], delta=.005)
        self.assertLess(sd[0, 2] ** 2, cov[0, 0, 0]+cov[0, 1, 1])

    def test_grouped_cv_keeps_redraws_and_balances_cells(self):
        y = np.repeat(np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), 20, axis=0)
        groups = np.repeat(np.arange(40).astype(str), 2)
        folds = W.grouped_folds(y, groups)
        np.testing.assert_array_equal(folds[::2], folds[1::2])
        for pair in np.unique(y, axis=0):
            counts = np.bincount(folds[(y == pair).all(1)], minlength=5)
            self.assertEqual(len(set(counts)), 1)

    def test_frozen_head_replays_multivariate_blr_and_affine_transform(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(25, 3)).astype(np.float32)
        phi = np.column_stack([features, np.ones(25)])
        y = rng.normal(size=(25, 2))
        mn, inv, alpha, sigma = EV.evidence_blr_multi(phi, y)
        affine, slope, temp = np.array([.1, -.2]), np.array([1.1, .9]), np.array([1.2, 1.3])
        head = WW.freeze_head(sources={}, config={}, arrays=dict(mu_f=np.zeros(3, dtype=np.float32),
                    sd_f=np.ones(3, dtype=np.float32),
                    Mn=mn, Lam_inv=inv, Sigma=sigma, a_aff=affine, b_aff=slope, T_cal=temp),
                    alpha=alpha, epi_median=.1, heldout_r2=[.5, .5], n_hold=5,
                    training_ids=["excluded"], precision={})
        b = WW.make_bundle(features, y, np.arange(25).astype(str), head, "fixture", "calibration")
        m, c, leverage = EV.predict_multi(phi, mn, inv, sigma, T_cal=temp*slope)
        np.testing.assert_array_equal(b["mu"], affine+slope*m)
        np.testing.assert_allclose(b["temperature_cov"], c)
        np.testing.assert_allclose(b["epistemic_cov"], leverage[:, None, None] * sigma * np.outer(slope, slope))

    def test_optimization_recovers_known_gaussian_scales_on_independent_draws(self):
        b = bundle(1500, 42)
        true_cov = .28 * b["residual_cov"]  # .25 residual + .03 frozen epistemic
        rng = np.random.default_rng(93)
        b["y"] = b["mu"] + rng.multivariate_normal([0, 0], true_cov, len(b["mu"]))
        spec, _ = W._fit(b["features"], b["mu"], b["epistemic_cov"], b["y"],
                         b["residual_cov"], np.ones(len(b["mu"]), dtype=bool), epochs=250)
        t = bundle(2500, 43, "test")
        t["y"] = t["mu"] + rng.multivariate_normal([0, 0], true_cov, len(t["mu"]))
        mu, cov = W.predict(spec, t["features"], t["mu"], t["epistemic_cov"])
        np.testing.assert_allclose(cov.mean(0), true_cov, rtol=.12)
        target = t["y"] @ W.DIRECTIONS.T
        means, sd = W.project(mu, cov)
        before_mu, before_sd = W.project(mu, t["temperature_cov"])
        self.assertLess(W.wis_numpy(target, means, sd).mean(),
                        .9*W.wis_numpy(target, before_mu, before_sd).mean())
        coverage = np.mean(abs(target-means) <= 1.959963984540054*sd, axis=0)
        self.assertTrue(np.all((coverage > .92) & (coverage < .98)), coverage)


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration = bundle()
        cls.calibrator = W.fit_calibrator(cls.calibration, epochs=12, patience=6)

    def test_fit_freeze_roundtrip_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"calibrator.json"
            W.save_calibrator(path, self.calibrator)
            saved = W.load_calibrator(path)
            self.assertEqual(saved["selected"], self.calibrator["selected"])
            with self.assertRaises(FileExistsError):
                W.save_calibrator(path, self.calibrator)
            value = relocated_json_loads(path.read_text())
            value["scale_model"]["center"][0] += 1
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                W.load_calibrator(path)

    def test_independent_report_and_disjoint_bins(self):
        test = bundle(60, 15, "test")
        # Grid ties exercise the ratio bins and their half-open boundaries.
        test["y"] = np.tile([[0., 0.], [0., 1.], [1., 0.]], (20, 1))
        report = W.evaluate(self.calibrator, test)
        self.assertTrue(report["means_unchanged"])
        rows = report["wis"]["by_ratio_bin"]
        self.assertEqual(sum(r["metrics"]["log_ratio"]["n"] for r in rows), 60)
        self.assertEqual(report["wis"]["probability"]["n_equal"], 20)
        self.assertEqual(len(report["wis"]["overall"]["log_ratio"]["levels"]), 11)

    def test_overlap_wrong_predictor_and_repeated_test_outbreaks_rejected(self):
        test = bundle(10, 15, "test")
        test["groups"][0] = self.calibration["groups"][0]
        with self.assertRaisesRegex(ValueError, "overlaps calibration"):
            W.evaluate(self.calibrator, test)
        test = bundle(10, 15, "test")
        test["provenance"]["predictor_id"] = "different"
        with self.assertRaisesRegex(ValueError, "different frozen predictor"):
            W.evaluate(self.calibrator, test)
        test = bundle(10, 15, "test")
        test["groups"][1] = test["groups"][0]
        with self.assertRaisesRegex(ValueError, "one observation"):
            W.evaluate(self.calibrator, test)
        cal = bundle()
        cal["groups"][0] = "training:0"
        with self.assertRaisesRegex(ValueError, "overlaps predictor fitting"):
            W.fit_calibrator(cal, epochs=1)

    def test_non_psd_rejected_and_prediction_without_labels(self):
        b = bundle()
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            W.validate_covariance([[1, 2], [2, 1]])
        before = torch.random.get_rng_state().clone()
        W.predict(self.calibrator, b["features"], b["mu"], b["epistemic_cov"])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_source_manifest_rejects_simulator_and_seed_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"cal.pt").write_bytes(b"calibration fixture")
            head = dict(sources={key: dict(sha256=key) for key in ("checkpoint", "training", "mobility")},
                        config=dict(T=56, tau=21), training_outbreak_ids=["old"], n_training=1)
            contract = dict(rt_timing="parent", mobility_timing="parent", dispersion_timing="parent",
                            window_start="2020-02-23", t_window=56, tau_r=21, mobility_sha256="mobility",
                            rt_sha256="rt", generation_pmf_sha256="gi", seeding={}, importation={}, nuisances={})
            manifest = dict(schema=WW.MANIFEST_SCHEMA, sources=head["sources"], datasets=dict(
                training=dict(sha256="training", simulation_contract=contract, simulation_seeds=[1]),
                calibration=dict(sha256=W.sha256(d/"cal.pt"), simulation_contract=contract,
                                 simulation_seeds=[2], previously_inspected=False)))
            path = d/"manifest.json"
            path.write_text(json.dumps(manifest))
            WW.validate_simulations(path, head, d/"cal.pt", "calibration", ["fresh"])
            manifest["datasets"]["calibration"]["simulation_contract"] = dict(contract, rt_timing="child")
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "simulator differs"):
                WW.validate_simulations(path, head, d/"cal.pt", "calibration", ["fresh"])
            manifest["datasets"]["calibration"]["simulation_contract"] = contract
            manifest["datasets"]["calibration"]["simulation_seeds"] = [1]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "seeds overlap training"):
                WW.validate_simulations(path, head, d/"cal.pt", "calibration", ["fresh"])


class ScriptIntegration(unittest.TestCase):
    def test_encoder_export_fit_saved_head_test_and_legacy_path(self):
        from torch_geometric.data import Data
        from gnn_tv_det import TVGNNDet
        with tempfile.TemporaryDirectory(prefix="joint-wis-test-") as tmp:
            d = Path(tmp)
            rng = np.random.default_rng(6)
            cfg = dict(h1=8, h2=8, h3=4, dropout=0., agg="mean", gcn_normalize="none",
                       add_self_loops=False, post_norm="batch", time_split=[3], feat_dim=4,
                       out_dim=2, B_MAX=21, T=6, TT=27, N=8, tau=3,
                       alpha_fixed=.125, alpha_range=None)
            for key in ("r_prior", "r_prior2"):
                cfg[key] = dict(r_lo=.025, r_hi=2.)
            with W.reproducible_cpu(6):
                model = TVGNNDet(**{k: cfg[k] for k in ("h1", "h2", "h3", "dropout", "agg",
                    "gcn_normalize", "add_self_loops", "post_norm", "time_split", "feat_dim", "out_dim")})
            torch.save(dict(model_state=model.state_dict(), config=cfg, epoch=1, best_val_mse=1.), d/"model.pt")
            torch.save(torch.eye(8).repeat(6, 1, 1), d/"A.pt")
            for which, n in (("training", 90), ("calibration", 30), ("test", 30)):
                rows = []
                for i in range(n):
                    y = rng.uniform(np.log(.025), np.log(2), 2)
                    rows.append(Data(x=torch.tensor(rng.poisson(10, (8, 27)), dtype=torch.float32),
                                     y=torch.tensor(y, dtype=torch.float32), alpha=torch.tensor([.125])))
                torch.save(rows, d/f"{which}.pt")
            sources = {k: WW.source(d/v) for k, v in
                       (("checkpoint", "model.pt"), ("mobility", "A.pt"), ("training", "training.pt"))}
            contract = dict(rt_timing="fixture", mobility_timing="fixture", dispersion_timing="fixture",
                            window_start="fixture", t_window=6, tau_r=3,
                            mobility_sha256=W.sha256(d/"A.pt"), rt_sha256="fixture", generation_pmf_sha256="fixture",
                            seeding={}, importation={}, nuisances={})
            manifest = dict(schema=WW.MANIFEST_SCHEMA, sources=sources, datasets={})
            for j, which in enumerate(("training", "calibration", "test")):
                manifest["datasets"][which] = dict(sha256=W.sha256(d/f"{which}.pt"),
                    simulation_contract=contract, simulation_seeds=list(range(j*1000, j*1000+(90 if j == 0 else 30))),
                    previously_inspected=False)
            W.write_json(d/"manifest.json", manifest)
            env = dict(os.environ, R_LO=".025", R_HI="2", R_LO2=".025", R_HI2="2",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

            def run(arguments):
                p = subprocess.run([sys.executable] + list(map(str, arguments)), env=env,
                                   capture_output=True, text=True, timeout=90)
                self.assertEqual(p.returncode, 0, p.stdout+"\n"+p.stderr)
                return p

            base = [(PACKAGE_ROOT / 'codes/empirical/eval_two_phase.py'), "--ckpt", d/"model.pt", "--A-pt", d/"A.pt", "--device", "cpu"]
            run(base+["--train-pt", d/"training.pt", "--wis-calibration-pt", d/"calibration.pt",
                      "--wis-export-dir", d/"export", "--wis-source-manifest", d/"manifest.json"])
            cal_bundle = W.load_bundle(d/"export/calibration.npz")
            run([(PACKAGE_ROOT / 'codes/empirical/test_joint_wis.py').with_name("run.py"), "fit", "--calibration", d/"export/calibration.npz",
                 "--out", d/"calibrator.json", "--epochs", "8", "--patience", "4"])
            # Remove all training data: saved-head inference must not refit or need them.
            (d/"training.pt").rename(d/"training_unavailable.pt")
            run(base+["--wis-head", d/"export/frozen_head.json", "--wis-calibrator", d/"calibrator.json",
                      "--test-pt", d/"test.pt", "--wis-export-dir", d/"evaluation",
                      "--wis-source-manifest", d/"manifest.json"])
            report_path = d/"evaluation/eval2p_model_wis_independent_test.json"
            report = relocated_json_loads(report_path.read_text())
            self.assertTrue(report["means_unchanged"])
            run([(PACKAGE_ROOT / 'codes/empirical/test_joint_wis.py').with_name("run.py"), "evaluate", "--test", d/"evaluation/test.npz",
                 "--calibrator", d/"calibrator.json", "--out", d/"standalone_test.json"])
            self.assertEqual(relocated_json_loads((d/"standalone_test.json").read_text())["wis"], report["wis"])
            test_bundle = W.load_bundle(d/"evaluation/test.npz")
            self.assertEqual(test_bundle["provenance"]["predictor_id"], cal_bundle["provenance"]["predictor_id"])
            self.assertEqual(test_bundle["provenance"]["simulation_record"]["observation_seed"],
                             cal_bundle["provenance"]["simulation_record"]["observation_seed"]+1)
            # The ordinary temperature path must still run with no WIS flags.
            run(base+["--train-pt", d/"training_unavailable.pt", "--test-pt", d/"test.pt",
                      "--out-dir", d/"legacy"])
            legacy = relocated_json_loads((d/"legacy/eval2p_model.json").read_text())
            exported = relocated_json_loads((d/"export/eval2p_model_wis_export.json").read_text())
            self.assertEqual(legacy["blr"], exported["blr"])
            # A genuine independent-test report is required by the application CLI.
            real = copy.deepcopy(test_bundle)
            real.pop("y")
            real["provenance"]["role"] = "real"
            W.save_bundle(d/"real.npz", real)
            run([(PACKAGE_ROOT / 'codes/empirical/test_joint_wis.py').with_name("run.py"), "apply", "--predictions", d/"real.npz",
                 "--calibrator", d/"calibrator.json", "--test-report", report_path, "--out", d/"real.json"])
            self.assertEqual(len(relocated_json_loads((d/"real.json").read_text())["p_post_gt_pre"]), 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
