import unittest
from unittest.mock import patch

import numpy as np

import run_sims
import run_all_M


class PolicyTimingTests(unittest.TestCase):
    def test_scoring_does_not_increase_policy_time(self):
        X = np.zeros((8, 2))
        D = np.arange(8) % 2
        y = np.zeros(8)
        clock = [0.]

        def evaluate(*args, **kwargs):
            clock[0] += 10.
            return {"value_mean": .25}

        with patch.object(run_sims, 'time') as timer, \
             patch.dict(run_sims.eval_classes, {ev: evaluate for ev in run_sims.eval_methods}):
            timer.perf_counter.side_effect = lambda: clock[0]
            row, _ = run_sims._evaluate_algorithm_group(
                ['uniform'], dataset='criteo', seed=1, mu_model_type='linear',
                ope_mu_hparams=None, X_pilot=X, D_pilot=D, y_pilot=y,
                Gamma_pilot=X, X_impl=X, D_impl=D, y_impl=y,
                mu_pilot_models=None, mu_pilot_oof=None, value_type_dast='dr',
                value_type_dams='dr', action_method='diff_in_means', min_leaf_size=1,
                n_folds_dams=2, treatment_cost=0., save_offline_data=False,
            )
        for algo in run_sims.UNIFORM_BENCHMARKS['criteo']:
            self.assertEqual(row[algo]['time'], 0.)
            self.assertEqual(row[algo]['time_scope'], 'policy_excluding_ope')
            self.assertEqual(row[algo]['dr'], .25)
        self.assertGreater(clock[0], 0.)

        with patch.object(run_all_M, 'time') as timer, \
             patch.dict(run_all_M.eval_classes, {ev: evaluate for ev in run_all_M.eval_methods}), \
             patch.object(run_all_M, 'fit_t_learner'), \
             patch.object(run_all_M, 'predict_mu_t_learner_matrix', return_value=X):
            timer.perf_counter.side_effect = lambda: clock[0]
            metrics, _ = run_all_M._evaluate_baseline(
                't_learner', X, D, y, X, D, y, None, 2, 1, 'linear',
            )
        self.assertEqual(metrics['time'], 0.)
        self.assertEqual(metrics['dr'], .25)

    def test_kmeans_dams_charges_only_selected_pilot_fit_once(self):
        import segmentation as seg

        X = np.arange(48, dtype=float).reshape(24, 2)
        D = np.arange(len(X)) % 2
        y = D.astype(float)
        gamma = np.zeros_like(X)
        clock = [0.]
        fit = seg.KMeansSeg.fit

        def timed_fit(model, rows, **kwargs):
            clock[0] += model.k
            return fit(model, rows, **kwargs)

        def select(*args, **kwargs):
            clock[0] += 10.
            return 2, 0.

        def silhouette(features, labelings):
            clock[0] += 40.
            return [2., 3.]  # baseline selects 3, DAMS selects 2

        with patch.object(run_sims, 'time') as timer, \
             patch.object(seg, 'perf_counter', side_effect=lambda: clock[0]), \
             patch.object(seg.KMeansSeg, 'fit', timed_fit), \
             patch.object(seg, '_select_cluster_M', side_effect=select), \
             patch.object(seg, 'kmeans_silhouette_scores', side_effect=silhouette), \
             patch.object(run_sims, 'M_candidates', [2, 3]), \
             patch.object(run_sims, '_record_ope_scores'):
            timer.perf_counter.side_effect = lambda: clock[0]
            for group in (['kmeans', 'kmeans_dams'], ['kmeans_dams']):
                row, _ = run_sims._evaluate_algorithm_group(
                    group, dataset='criteo', seed=1, mu_model_type='linear',
                    ope_mu_hparams=None, X_pilot=X, D_pilot=D, y_pilot=y,
                    Gamma_pilot=gamma, X_impl=X, D_impl=D, y_impl=y,
                    mu_pilot_models=None, mu_pilot_oof=None, value_type_dast='dr',
                    value_type_dams='dr', action_method='diff_in_means', min_leaf_size=1,
                    n_folds_dams=2, dams_folds=[None, None], treatment_cost=0.,
                    save_offline_data=False,
                )
                self.assertEqual(row['kmeans_dams']['time'], 12.)
                if 'kmeans' in group:
                    self.assertEqual(row['kmeans']['time'], 45.)
                    self.assertEqual(clock[0], 55.)  # no second fit

    def _run_group(self, algorithms, **kwargs):
        X = np.arange(48, dtype=float).reshape(24, 2)
        D = np.arange(len(X)) % 2
        folds = [(a, b, X[a], X[b]) for a, b in
                 [(slice(None, 12), slice(12, None)), (slice(12, None), slice(None, 12))]]
        with patch.object(run_sims, '_record_ope_scores'):
            return run_sims._evaluate_algorithm_group(
                algorithms, dataset='criteo', seed=1, mu_model_type='linear',
                ope_mu_hparams=None, X_pilot=X, D_pilot=D, y_pilot=D.astype(float),
                Gamma_pilot=X, X_impl=X, D_impl=D, y_impl=D.astype(float),
                mu_pilot_models=None, mu_pilot_oof=None, value_type_dast='dr',
                value_type_dams='dr', action_method='diff_in_means', min_leaf_size=1,
                n_folds_dams=2, dams_folds=folds, mst_dams_folds=folds, treatment_cost=0.,
                save_offline_data=False, **kwargs,
            )[0]

    def test_gmm_and_clr_charge_selected_fit_and_classifier_once(self):
        import os
        from types import SimpleNamespace
        import segmentation as seg

        clock = [0.]

        def classifier(model, X):
            clock[0] += 5.
            model._core.clf.classes_ = np.arange(model.k)

        def fit(model, X, *args, fit_classifier=True, **kwargs):
            clock[0] += model.k
            if isinstance(model, seg.GMMSeg):
                model.model = SimpleNamespace(predict=lambda rows: assign(model, rows))
            if isinstance(model, seg.CLRSeg):
                model._core = SimpleNamespace(clf=SimpleNamespace())
                if fit_classifier:
                    classifier(model, X)

        def assign(model, X):
            return np.arange(len(X)) % model.k

        def bic(model, *args):
            clock[0] += 30.
            return model.k

        def select(*args, **kwargs):
            clock[0] += 10.
            return selected, 0.

        with patch.dict(os.environ, {'_DAS_REUSE_CLUSTER_FITS': '1'}), \
             patch.object(run_sims, 'time') as timer, \
             patch.object(seg, 'perf_counter', side_effect=lambda: clock[0]), \
             patch.object(seg.GMMSeg, 'fit', fit), patch.object(seg.GMMSeg, 'assign', assign), \
             patch.object(seg.GMMSeg, 'bic', bic), patch.object(seg, 'clr_bic_score', bic), \
             patch.object(seg.CLRSeg, 'fit', fit), patch.object(seg.CLRSeg, 'assign', assign), \
             patch.object(seg.CLRSeg, 'fit_classifier', classifier), \
             patch.object(seg, '_select_cluster_M', side_effect=select), \
             patch.object(run_sims, 'M_candidates', [2, 3]):
            timer.perf_counter.side_effect = lambda: clock[0]
            for selected in (2, 3):  # BIC always selects 2
                for baseline in (True, False):
                    group = ['gmm_dams', 'clr_dams']
                    if baseline:
                        group += ['gmm', 'clr']
                    row = self._run_group(group)
                    self.assertEqual(row['gmm_dams']['time'], 10. + selected)
                    self.assertEqual(row['clr_dams']['time'], 10. + selected + 5.)

    def test_mst_and_mst_dams_each_charge_one_pilot_build(self):
        import segmentation as seg

        clock = [0.]
        build = seg.MSTree.build

        def timed_build(tree):
            clock[0] += 7. if len(tree.logistic_x) == 24 else 1.
            return build(tree)

        with patch.object(run_sims, 'time') as timer, \
             patch.object(seg.MSTree, 'build', timed_build), \
             patch.object(run_sims, 'M_candidates', [1, 2]):
            timer.perf_counter.side_effect = lambda: clock[0]
            row = self._run_group(['mst', 'mst-dams'], mst_action_method='diff_in_means',
                                  mst_config={'max_depth': 1, 'min_leaf_size': 1})
        self.assertEqual(row['mst']['time'], 7.)
        self.assertEqual(row['mst-dams']['time'], 9.)  # two folds and one pilot
