import os
import unittest
from unittest.mock import patch

import numpy as np
from sklearn import config_context
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import clr
import scoring
import run_sims
import segmentation as seg
from scoring import kmeans_silhouette_score


class ClusterScalingTests(unittest.TestCase):
    def test_shared_silhouette_matches_independent_scores_exactly(self):
        rng = np.random.default_rng(42)
        ids = np.arange(513)
        labels = [ids * 0, ids % 3, ids, np.where(ids == 0, 9, ids % 2), ids % 8]
        for dtype in (np.float32, np.float64):
            X = rng.normal(size=(len(ids), 12)).astype(dtype)
            X[1:12] = X[0]
            with config_context(working_memory=1):
                expected = [silhouette_score(X, y) if 1 < len(np.unique(y)) < len(y)
                            else -np.inf for y in labels]
                with patch.object(scoring, 'pairwise_distances_chunked',
                                  wraps=scoring.pairwise_distances_chunked) as distances:
                    self.assertEqual(scoring.kmeans_silhouette_scores(X, labels), expected)
                    self.assertEqual(distances.call_count, 1)
                self.assertEqual(scoring.kmeans_silhouette_scores(X, [ids]), [-np.inf])

    def test_shared_pilot_matches_independent_fits(self):
        X = self.X
        candidates = [3, 1, 2, 4]
        for standardize in (True, False):
            for kind, kwargs in [('kmeans', {}), ('gmm', {'covariance_type': 'diag'}),
                                 ('gmm', {'covariance_type': 'full'})]:
                run = getattr(seg, f'run_{kind}_segmentation')
                cache = {}
                with patch.object(seg, 'StandardScaler', wraps=StandardScaler) as scaler:
                    model, labels, selected = run(X, candidates, 42, standardize=standardize,
                                                  full_fits=cache, **kwargs)
                    self.assertEqual(scaler.call_count, int(standardize))
                scores = {}
                for m in candidates:
                    cls = seg.KMeansSeg if kind == 'kmeans' else seg.GMMSeg
                    ref = cls(m, random_state=42, **kwargs).fit(X, standardize=standardize)
                    np.testing.assert_array_equal(cache[m].assign(X + 1), ref.assign(X + 1))
                    if kind == 'kmeans':
                        scores[m] = kmeans_silhouette_score(ref, X)
                        np.testing.assert_array_equal(cache[m].model.cluster_centers_,
                                                      ref.model.cluster_centers_)
                    else:
                        scores[m] = -ref.bic(X)
                        self.assertEqual(cache[m].bic(X), ref.bic(X))
                self.assertEqual(selected, max(scores, key=scores.get))
                self.assertIs(model, cache[selected])
                np.testing.assert_array_equal(labels, model.assign(X))

    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(120, 3)) * [100, 1, .01] + [10, 0, 5]
        self.D = np.tile([0, 1], 60)
        self.y = rng.integers(2, size=120).astype(float)
        self.gamma = rng.normal(size=(120, 2))

    def test_selection_and_assignment_use_training_scale(self):
        X, D, y = self.X, self.D, self.y
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        test = X[:10] + [50, 1, .01]
        km = seg.KMeansSeg(2).fit(X)
        np.testing.assert_array_equal(km.assign(test), km.model.predict(scaler.transform(test)))
        self.assertAlmostEqual(kmeans_silhouette_score(km, X), silhouette_score(Z, km.assign(X)))
        gm = seg.GMMSeg(2).fit(X)
        self.assertAlmostEqual(gm.bic(X), gm.model.bic(Z))
        np.testing.assert_array_equal(gm.assign(test), gm.model.predict(scaler.transform(test)))
        with patch.object(clr, 'best_clr', wraps=clr.best_clr) as fit:
            model = clr.CLRSeg(2, num_tries=1).fit(X, D, y, seeded=True, fit_classifier=False)
        np.testing.assert_allclose(fit.call_args.args[0], np.column_stack([Z, D]))
        model.fit_classifier(X)
        np.testing.assert_array_equal(model.assign(test), model._core.predict(scaler.transform(test)))
        with patch.object(clr, 'bic_score', return_value=0) as bic:
            clr.clr_bic_score(model, X, D, y)
        np.testing.assert_allclose(bic.call_args.args[0], np.column_stack([Z, D]))

    def test_legacy_cached_workers_preserve_original_scale(self):
        for inputs, expected in [({}, False), ({"standardize_clusters": True}, True)]:
            with patch.object(run_sims, "_pkl_load", return_value=(inputs, None, None)), \
                 patch.object(run_sims, "_evaluate_algorithm_group") as evaluate:
                run_sims._evaluate_cached_group(("kmeans",), "unused")
                self.assertIs(evaluate.call_args.kwargs["standardize_clusters"], expected)
        for model in (seg.KMeansSeg(2), seg.GMMSeg(2)):
            model.fit(self.X, standardize=False)
            np.testing.assert_array_equal(model.transform(self.X), self.X)
        legacy = clr.CLRSeg(2, num_tries=1).fit(
            self.X, self.D, self.y, seeded=True, standardize=False, standardize_logistic=True,
        )
        np.testing.assert_array_equal(legacy.transform(self.X), self.X)
        np.testing.assert_allclose(legacy.logistic_features(self.X), StandardScaler().fit_transform(self.X))

    def test_all_six_use_raw_pilot_and_fold_training_rows(self):
        X, D, y, gamma = self.X, self.D, self.y, self.gamma
        impl = X[:20] + 1000
        first, second = np.split(np.arange(len(X)), 2)
        folds = [(t, v, gamma[t], gamma[v]) for t, v in [(first, second), (second, first)]]
        original_fit = StandardScaler.fit
        training_rows = []

        def track(scaler, rows, *args, **kwargs):
            training_rows.append(rows.copy())
            return original_fit(scaler, rows, *args, **kwargs)

        historical = StandardScaler().fit(np.vstack([X, impl]))
        with patch.object(StandardScaler, 'fit', track), patch.object(run_sims, 'M_candidates', [2]), \
             patch.dict(os.environ, {'_DAS_REUSE_CLUSTER_FITS': '1'}), \
             patch.object(run_sims, '_record_ope_scores') as ope, \
             patch.object(seg, 'dams_score', wraps=seg.dams_score) as score:
            run_sims._evaluate_algorithm_group(
                sorted(run_sims.CLUSTER_ALGORITHMS), dataset='hillstrom', seed=42,
                mu_model_type='linear', ope_mu_hparams=None, mu_pilot_models=None,
                mu_pilot_oof=None, X_pilot=X, D_pilot=D, y_pilot=y, Gamma_pilot=gamma,
                X_impl=impl, D_impl=D[:20], y_impl=y[:20], segment_scaler=historical,
                dams_folds=folds, n_folds_dams=2, value_type_dast='dr', value_type_dams='dr',
                action_method='logistic', min_leaf_size=2, treatment_cost=0., save_offline_data=False,
            )
        self.assertEqual(ope.call_count, 6)
        for call in ope.call_args_list:
            np.testing.assert_array_equal(call.kwargs['X_impl'], impl)
        self.assertEqual(score.call_count, 6)
        for call, (train, val, _, _) in zip(score.call_args_list, folds * 3):
            args = call.kwargs
            expected = StandardScaler().fit(X[train]).transform(X[val])
            np.testing.assert_array_equal(args['X_val'], expected)
            np.testing.assert_array_equal(args['seg_model'].transform(expected), expected)
        self.assertTrue(any(np.array_equal(rows, X) for rows in training_rows))
        for rows in training_rows:
            self.assertTrue(any(np.array_equal(rows, data) for data in (X, X[first], X[second])))

    def test_fold_reuse_and_kmeans_pilot_cache(self):
        X, D, y, gamma = self.X, self.D, self.y, self.gamma
        halves = np.split(np.arange(len(X)), 2)
        folds = [(t, v, gamma[t], gamma[v]) for t, v in zip(halves, halves[::-1])]
        candidates = [3, 2]
        cache = {}
        seg.run_kmeans_segmentation(X, candidates, 42, full_fits=cache)
        self.assertEqual(set(cache), set(candidates))
        for kind in ('kmeans', 'gmm', 'clr'):
            with self.subTest(kind=kind):
                run = getattr(seg, f'run_{kind}_dams_segmentation')
                args = (X, D, y, gamma, candidates, 42, 'dr', 'diff_in_means', 2)
                with patch.object(seg, 'StandardScaler', wraps=StandardScaler) as scaler, \
                     patch.object(seg, 'dams_score', wraps=seg.dams_score) as score:
                    model, labels, selected = run(
                        *args, dams_folds=folds, full_fits=cache if kind == 'kmeans' else {},
                    )
                self.assertEqual(scaler.call_count, 2 + int(kind == 'gmm'))
                self.assertEqual(score.call_count, 4)
                for i in (0, 2):
                    self.assertIs(score.call_args_list[i].kwargs['X_val'],
                                  score.call_args_list[i + 1].kwargs['X_val'])
                if kind == 'kmeans':
                    self.assertIs(model, cache[selected])
                    ref, ref_labels, ref_M = run(*args, dams_folds=folds)
                    self.assertEqual(selected, ref_M)
                    np.testing.assert_array_equal(labels, ref_labels)
                    np.testing.assert_array_equal(model.assign(X + 1), ref.assign(X + 1))
