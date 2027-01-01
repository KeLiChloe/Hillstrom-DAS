import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import clr
import run_sims
import segmentation as seg


class CLROptimizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(120, 4))
        self.D = rng.integers(2, size=120)
        self.y = rng.integers(2, size=120)

    def test_one_plane_and_independent_restarts(self):
        for k, expected in [(1, 1), (2, 8)]:
            with patch.object(clr, 'clr', wraps=clr.clr) as run:
                model = clr.CLRSeg(k).fit(self.X, self.D, self.y, seeded=True,
                                          fit_classifier=False)
                self.assertEqual(run.call_count, expected)
                self.assertTrue(all(not m.warm_start for m in model.models))

    def test_constant_assignment_preserves_labels_without_classifier(self):
        for k, label in [(1, 0), (3, 2)]:
            for immediate in (True, False):
                labels = np.full(len(self.X), label, dtype=np.int32)
                result = (labels, [None] * k, np.eye(k)[label], 0.)
                with patch.object(clr, 'best_clr', return_value=result), \
                     patch.object(clr.RandomForestClassifier, 'fit', side_effect=AssertionError), \
                     patch.object(clr.RandomForestClassifier, 'predict', side_effect=AssertionError):
                    model = clr.CLRSeg(k).fit(self.X, self.D, self.y, fit_classifier=immediate)
                    if not immediate:
                        model.fit_classifier(self.X)
                    np.testing.assert_array_equal(model.cluster_labels, np.full(len(self.X), label))
                    np.testing.assert_array_equal(model.assign(self.X[:7]), np.full(7, label))

    def test_only_moved_planes_recompute(self):
        initial = np.repeat(np.arange(3), 4)
        after = initial.copy()
        after[0] = 1
        y = np.arange(12) % 2
        fits = []
        def fit(model, rows, outcomes):
            self.assertFalse(model.warm_start)
            fits.append(model)
            return model.fit(rows, outcomes) is model

        # A single move affects planes 0 and 1. Plane 2 must keep its scores.
        losses = [(after != i).astype(float) for i in [0, 1, 2, 0, 1]]
        with patch.object(clr, 'fit_plane_model', side_effect=fit), \
             patch.object(clr, 'plane_predict_loss', side_effect=losses) as predict:
            labels, models, _, _ = clr.clr(self.X[:12], y, 3, 0.001, cluster_labels=initial)
        np.testing.assert_array_equal(labels, after)
        self.assertEqual(predict.call_count, 5)
        self.assertEqual(fits, [models[i] for i in [0, 1, 2, 0, 1]])

    def test_prepared_pilot_and_fold_boundaries(self):
        X, D, y = self.X, self.D, self.y
        gamma = np.zeros((len(X), 2))
        a, b = np.split(np.arange(len(X)), 2)
        folds = [(t, v, gamma[t], gamma[v]) for t, v in [(a, b), (b, a)]]
        cache = {}
        with patch.object(seg, 'prepare_clr_features', wraps=clr.prepare_clr_features) as prep, \
             patch.object(clr, 'best_clr', wraps=clr.best_clr) as fit:
            seg.run_clr_segmentation(X, D, y, [1, 2], 42, full_fits=cache)
            model, _, selected = seg.run_clr_dams_segmentation(
                X, D, y, gamma, [1, 2], 42, 'dr', 'diff_in_means', 2,
                dams_folds=folds, full_fits=cache)
        self.assertIs(model, cache[selected])
        self.assertEqual(prep.call_count, 3)
        matrices = [call.args[0] for call in fit.call_args_list]
        self.assertEqual(len(matrices), 6)
        for i, rows in zip((0, 2, 4), (np.arange(len(X)), a, b)):
            self.assertIs(matrices[i], matrices[i + 1])
            expected = clr.prepare_clr_features(X[rows], D[rows])
            np.testing.assert_array_equal(matrices[i], expected.X_D)
        self.assertIsNot(matrices[2], matrices[4])

    def test_running_parent_keeps_checkpoint_clr_settings(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "sample_frac_100.pkl"
            run_sims._pkl_dump(checkpoint, {"params": {"clr_num_tries": 4, "clr_warm_start": True}})
            cache = checkpoint.parent / ".sample_frac_100.cache-id.groups"
            cache.mkdir()
            inputs = cache / "42.inputs"
            run_sims._pkl_dump(inputs, ({}, None, None))
            with patch.object(run_sims, "_evaluate_algorithm_group") as evaluate:
                run_sims._evaluate_cached_group(("clr", "clr_dams"), inputs)
                self.assertEqual(evaluate.call_args.kwargs["clr_options"],
                                 {"num_tries": 4, "warm_start": True})

    def test_new_parameters_omit_clr_settings_and_resume_honors_saved_values(self):
        with TemporaryDirectory() as directory, patch.object(run_sims, "ALGO_LIST", ["clr"]), \
                patch.object(run_sims, "_run_independent_groups") as dispatch, \
                patch.object(run_sims, "simulation_progress"), patch.dict("os.environ"):
            path = str(Path(directory) / "sample_frac_100.pkl")
            options = dict(N_sim=2, sample_frac=1., pilot_frac=.5, train_frac=.7,
                           dataset="hillstrom", target_col="conversion", mu_model_type="linear",
                           out_path=path, seed_sequence=1088, action_method="diff_in_means",
                           value_type_dast="dr", value_type_dams="dr", min_leaf_size=None,
                           save_offline_data=False, algo_jobs=2)
            run_sims.run_multiple_experiments(**options)
            data, worker_options = dispatch.call_args.args[:2]
            self.assertNotIn("clr_num_tries", data["params"])
            self.assertNotIn("clr_warm_start", data["params"])
            self.assertEqual(worker_options["clr_options"], run_sims._clr_options({}))
            data["params"].update(clr_num_tries=4, clr_warm_start=True)
            run_sims._pkl_dump(path, data)
            run_sims.run_multiple_experiments(**options)
            self.assertEqual(dispatch.call_args.args[1]["clr_options"],
                             {"num_tries": 4, "warm_start": True})
