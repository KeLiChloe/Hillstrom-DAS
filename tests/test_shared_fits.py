"""Cross-mu fits must leave selection, policy assignment and evaluation independent."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import os
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.dummy import DummyRegressor
from threadpoolctl import threadpool_limits

import mst
import run_sims as sims
import segmentation as seg
from dast import DASTree
import shared_fits as cache


def _concurrent_build(root):
    def compute():
        sleep(.1)
        return os.getpid()
    with cache.shared_fits(root, 'test', 'response', 123) as state:
        value = cache.cached('test', (np.arange(12),), compute)
        return value, state.hits, state.misses


def signature(node):
    return (node.indices.tolist(), node.value, node.split_feature, node.split_threshold,
            node.segment_id, getattr(node, 'action', None),
            None if node.is_leaf else (signature(node.left), signature(node.right)))


class SharedFitsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        rng = np.random.default_rng(42)
        self.X = rng.integers(0, 5, (120, 3)).astype(float)
        self.D = np.arange(120) % 2
        self.y = rng.integers(2, size=120).astype(float)
        self.gamma = rng.normal(size=(120, 2))

    def test_single_writer_and_recovery(self):
        with ProcessPoolExecutor(2, mp_context=get_context('spawn')) as pool:
            a, b = pool.map(_concurrent_build, [self.root] * 2)
        self.assertEqual(a[0], b[0])
        self.assertEqual((a[1] + b[1], a[2] + b[2]), (1, 1))
        next(Path(self.root).rglob('*.fit')).write_bytes(b'truncated')
        with self.assertWarns(UserWarning):
            self.assertEqual(_concurrent_build(self.root)[2], 1)

    def test_time_and_failed_fit(self):
        with cache.shared_fits(self.root, 'test', 'response', 1):
            with self.assertRaises(ZeroDivisionError):
                cache.cached('test', (), lambda: 1/0)
            with patch.object(cache, 'perf_counter', side_effect=[0., 2., 9., 10., 10., 60.]):
                self.assertEqual(cache.cached('test', (), lambda: 7), 7)
                self.assertEqual(cache.take_adjustment(), -3.)
                self.assertEqual(cache.cached('test', (), lambda: 99), 7)
                self.assertEqual(cache.take_adjustment(), -43.)
                self.assertEqual(cache.take_adjustment(), 0.)

    @threadpool_limits.wrap(limits=1)
    def test_logistic_actions_reused_but_values_and_splits_recomputed(self):
        def build(gamma, c=.1, cost=.0, X=None):
            X = self.X if X is None else X
            tree = DASTree(X, self.y, self.D, gamma, seg.dast_candidate_thresholds(X),
                            1, 'dr', 'logistic', cost, logistic_action_c=c, standardize_logistic=True)
            tree.build(4)
            return signature(tree.root), tree.tie_stats()

        expected = build(-self.gamma)
        with cache.shared_fits(self.root, 'test', 'response', 1) as state:
            initial = build(self.gamma)
            self.assertNotEqual(initial, expected)
            self.assertEqual(build(-self.gamma), expected)
            self.assertGreater(state.hits, 0)
            misses = state.misses
            with patch('estimation._fit_logistic_or_fallback', side_effect=AssertionError):
                self.assertEqual(build(-self.gamma), expected)
            self.assertEqual(state.misses, misses)
            for kw in [dict(c=1.), dict(cost=.1), dict(X=self.X[::-1])]:
                misses = state.misses
                build(self.gamma, **kw)
                self.assertGreater(state.misses, misses)

    def test_seed_row_order_and_gmm_covariance_are_isolated(self):
        def select(seed, X, covariance):
            with cache.shared_fits(self.root, 'test', 'response', seed) as state:
                seg.run_gmm_segmentation(X, [1, 2], seed, covariance_type=covariance)
                return state.hits
        self.assertEqual(select(1, self.X, 'diag'), 0)
        self.assertEqual(select(1, self.X.copy(), 'diag'), 1)
        self.assertEqual(select(1, self.X[::-1], 'diag'), 0)
        self.assertEqual(select(1, self.X, 'full'), 0)
        self.assertEqual(select(2, self.X, 'diag'), 0)

    @threadpool_limits.wrap(limits=1)
    def test_mst_first_threshold_and_cache_isolation(self):
        H = {j: [3.8, 3., 0.1, 0., 2., 2.7, 1.] for j in range(3)}
        def build(leaf):
            tree = mst.MSTree(self.X, self.y, self.D, H, leaf, 3, standardize_logistic=True)
            tree.build()
            return tree
        def exhaustive(tree, values, thresholds, treatment):
            return ((t, False) for t in thresholds)
        with patch.object(mst.MSTree, '_admissible_cuts', exhaustive):
            reference = signature(build(2).root)
        with cache.shared_fits(self.root, 'test', 'response', 1) as state:
            tree = build(2)
            self.assertEqual(signature(tree.root), reference)
            tree.prune_to_M(1)
            restored = build(2)
            self.assertEqual(signature(restored.root), reference)
            self.assertTrue(all(a is b for a, b in zip(restored.leaf_nodes, restored._get_leaf_nodes())))
            build(3)
            self.assertEqual((state.hits, state.misses), (1, 2))

    @threadpool_limits.wrap(limits=1)
    def test_all_cluster_pairs_and_mst_across_mu(self):
        X, D, y = self.X, self.D, self.y
        groups = sorted(sims.CLUSTER_ALGORITHMS) + ['mst', 'mst-dams', 'dast-logistic-action']
        a, b = np.split(np.arange(len(X)), 2)
        def run(root, gamma, mu):
            folds = [(t, v, gamma[t], gamma[v]) for t, v in [(a, b), (b, a)]]
            mean = .2 if mu == 'linear' else .7
            models = {j: DummyRegressor(strategy='constant', constant=mean).fit(X, y)
                      for j in (0, 1)}
            with patch.object(sims, '_record_ope_scores', wraps=sims._record_ope_scores) as ope:
                row, actions = sims._evaluate_algorithm_group(
                    groups, dataset='criteo', seed=42, target='conversion', fit_cache_dir=root,
                    mu_model_type=mu, ope_mu_hparams=None, mu_pilot_models=models, mu_pilot_oof=None,
                    X_pilot=X, D_pilot=D, y_pilot=y, Gamma_pilot=gamma, dams_folds=folds,
                    mst_dams_folds=folds, mst_config={'max_depth': 1, 'min_leaf_size': 2},
                    X_impl=X[:20]+.5, D_impl=D[:20], y_impl=y[:20], n_folds_dams=2,
                    value_type_dast='dr', value_type_dams='dr', action_method='gamma',
                    min_leaf_size=2, treatment_cost=0., save_offline_data=True)
                self.assertEqual(ope.call_count, len(groups))
                self.assertTrue(all(c.kwargs['mu_models'] is models for c in ope.call_args_list))
            for algo in groups:
                self.assertGreater(row[algo].pop('time'), 0)
                self.assertAlmostEqual(row[algo]['dm'], mean)
            return row, {k: v.tolist() for k, v in actions.items()}

        with patch.dict(os.environ, {'_DAS_REUSE_CLUSTER_FITS': '1'}), \
             patch.object(sims, 'M_candidates', (1, 2, 3)):
            cold = run(self.root, self.gamma, 'linear')
            expected = run(None, -self.gamma, 'logistic')
            self.assertNotEqual(cold[1], expected[1])
            with patch.object(seg.KMeansSeg, 'fit', side_effect=AssertionError), \
                 patch.object(seg.GMMSeg, 'fit', side_effect=AssertionError), \
                 patch.object(seg.CLRSeg, 'fit', side_effect=AssertionError):
                self.assertEqual(run(self.root, -self.gamma, 'logistic'), expected)
