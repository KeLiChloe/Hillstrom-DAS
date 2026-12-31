"""Regression tests for shared-fit contention during dynamic seed scheduling."""
from concurrent.futures import Future
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.dummy import DummyRegressor

import run_sims as sims
import shared_fits as fits


class FitDeferralTests(unittest.TestCase):
    def test_only_lock_contention_is_deferred(self):
        with TemporaryDirectory() as root, fits.shared_fits(
            root, "test", "response", 7, defer_busy=True
        ) as state:
            state.directory.mkdir(parents=True)
            path = state.directory / f"demo-{fits.digest('demo')}.lock"
            with path.open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                with self.assertRaises(fits.FitBusy) as busy:
                    fits.cached("demo", (), lambda: self.fail("duplicate computation"))
                self.assertTrue(fits.fit_lock_busy(busy.exception.args[0]))
            # Writer disappeared without publishing. Another process can rebuild.
            self.assertFalse(fits.fit_lock_busy(path))
            self.assertEqual(fits.cached("demo", (), lambda: 123), 123)
            self.assertEqual((state.hits, state.misses), (0, 1))
            with path.open("a") as reader:
                fcntl.flock(reader, fcntl.LOCK_EX)
                self.assertEqual(fits.cached("demo", (), lambda: 456), 123)
                self.assertEqual((state.hits, state.misses), (1, 1))
            with self.assertRaises(BlockingIOError):
                fits.cached("other", (), lambda: self._fail_build())

    @staticmethod
    def _fail_build():
        raise BlockingIOError("real build error")

    def test_interrupt_with_all_tasks_deferred_resumes_same_seed(self):
        class Slot:
            def __init__(self, **kwargs):
                pass

            def submit(self, evaluate, group, path, *, defer_busy):
                future = Future()
                if blocked:
                    future.set_exception(fits.FitBusy("busy.lock"))
                else:
                    future.set_result(({"seed": int(path.stem), "mst": {"best_M": 2}}, {}))
                return future

            def shutdown(self, **kwargs):
                pass

        with TemporaryDirectory() as root, patch.object(sims, "ProcessPoolExecutor", Slot), \
                patch.object(sims, "simulation_progress"), \
                patch.object(sims, "_prepare_simulation", return_value=({}, None)) as prepare:
            output = Path(root) / "sample.pkl"
            data = {"results": [], "params": dict(out_path=str(output), dataset="criteo",
                    seeds=[], N_sim=1, attempts_used=0, algorithm_groups=[["mst"]])}
            args = dict(options=dict(save_offline_data=False, fit_cache_dir=root),
                        jobs=2, seed_rng=None, fixed_seeds=[71], max_attempts=5)
            blocked = True
            with patch.object(sims, "fit_lock_busy", return_value=True), \
                    patch.object(sims.time, "sleep", side_effect=InterruptedError), \
                    self.assertRaises(InterruptedError):
                sims._run_independent_groups(data, **args)
            self.assertFalse(list(Path(root).rglob("*.part")))
            saved = sims._pkl_load(output)
            self.assertEqual(saved["params"]["seed_plan"], [71])
            self.assertEqual(saved["results"], [])
            blocked = False
            sims._run_independent_groups(saved, **args)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(saved["params"]["seeds"], [71])
            self.assertFalse(saved["params"]["seed_failures"])

    def test_one_slot_uses_later_seed_then_replays_partial_fold(self):
        # A real spawn worker must get past a locked fold, without dropping
        # the seed, saving half an algorithm group, or rerunning preparation.
        with TemporaryDirectory() as root:
            seeds = [71, 42]
            group = ("kmeans", "kmeans_dams")
            output = Path(root) / "sample.pkl"
            side = Path(root) / "sample_stz.pkl"
            data = {"results": [], "params": dict(
                out_path=str(output), stz_path=str(side), dataset="criteo", seeds=[],
                N_sim=2, attempts_used=0, algorithm_groups=[list(group)])}

            def prepare(seed, **options):
                rng = np.random.default_rng(seed)
                X = rng.normal(size=(120, 3))
                D = np.arange(len(X)) % 2
                y = rng.integers(2, size=len(X)).astype(float)
                gamma = rng.normal(size=(len(X), 2))
                a, b = np.split(np.arange(len(X)), 2)
                folds = [(t, v, gamma[t], gamma[v]) for t, v in [(a, b), (b, a)]]
                models = {j: DummyRegressor(strategy="mean").fit(X, y) for j in (0, 1)}
                inputs = dict(dataset="criteo", seed=seed, target="conversion",
                              fit_cache_dir=root, mu_model_type="linear", ope_mu_hparams=None,
                              mu_pilot_models=models, mu_pilot_oof=None,
                              X_pilot=X, D_pilot=D, y_pilot=y, Gamma_pilot=gamma, dams_folds=folds,
                              X_impl=X[:20]+.5, D_impl=D[:20], y_impl=y[:20], n_folds_dams=2,
                              value_type_dast="dr", value_type_dams="dr", action_method="gamma",
                              min_leaf_size=2, treatment_cost=0., save_offline_data=True,
                              standardize_clusters=True, training_only_scaling=True)
                offline = dict(impl_customer_id=np.arange(20), D_impl=D[:20], y_impl=y[:20],
                               D_cohort=D, y_cohort=y, cohort_size=len(X))
                return inputs, offline

            expected = {}
            for seed in seeds:
                inputs, _ = prepare(seed)
                expected[seed] = sims._evaluate_algorithm_group(group, **inputs)
            with fits.shared_fits(root, "criteo", "conversion", seeds[0]) as session:
                fold = next(session.directory.glob("kmeans-fold-*.fit"))
            payload = fold.read_bytes()
            fold.unlink()
            order = []
            with fold.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)

                def progress(data, **kwargs):
                    if data["results"] and not order:
                        order.append(data["results"][0]["seed"])
                        fold.write_bytes(payload)
                        fcntl.flock(lock, fcntl.LOCK_UN)

                watchdog = Timer(90, fcntl.flock, (lock, fcntl.LOCK_UN))
                watchdog.start()
                try:
                    with patch.object(sims, "simulation_progress", progress), \
                         patch.object(sims, "_prepare_simulation", side_effect=prepare) as prep:
                        sims._run_independent_groups(
                            data, dict(save_offline_data=True, fit_cache_dir=root), jobs=1,
                            seed_rng=None, fixed_seeds=seeds, max_attempts=10, group_jobs=1)
                    self.assertEqual(prep.call_count, 2)
                finally:
                    watchdog.cancel()
            self.assertEqual(order, [42])
            saved = sims._pkl_load(output)
            self.assertEqual(saved["params"]["seeds"], seeds)
            self.assertFalse(saved["params"]["seed_failures"])
            for row, impl in zip(saved["results"], sims._pkl_load(side)["results"]):
                self.assertEqual(row["seed"], impl["seed"])
                ref, actions = expected[row["seed"]]
                for algo in group:
                    self.assertGreater(row[algo].pop("time"), 0.)
                    ref[algo].pop("time")
                    np.testing.assert_array_equal(impl["implementation"]["actions"][algo], actions[algo])
                self.assertEqual(row, ref)
