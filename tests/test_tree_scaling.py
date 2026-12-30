import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

import segmentation as seg
from dast import DASTree


class TreeScalingTests(unittest.TestCase):
    def test_tied_gain_uses_standardized_variance_with_raw_thresholds(self):
        # The binary column explains more standardized variance, while the
        # first column would dominate in its original units.
        x = np.array([[1000. * i, b] for i in range(12)
                      for b in (0., 1.) for _ in range(4)])
        d = np.arange(len(x)) % 2
        h = {0: np.arange(500., 11000., 1000.), 1: [.5]}
        args = (x, d, d, np.ones((len(x), 2)), h, 1, 'dr', 'gamma')
        raw = DASTree(*args)
        raw.build(2)
        self.assertEqual(raw.root.split_feature, 0)
        tree = DASTree(*args, standardize_variance=True)
        tree.build(2)
        self.assertGreater(tree.root.best_candidate_count, 8)
        self.assertEqual((tree.root.split_feature, tree.root.split_threshold), (1, .5))
        ref, gain, _ = tree._find_best_split_reference(tree.root)
        self.assertEqual((ref[0], ref[1], gain), (1, .5, 0.))
        np.testing.assert_array_equal(tree.root.left.indices, ref[2])
        np.testing.assert_array_equal(tree.root.right.indices, ref[3])
        np.testing.assert_array_equal(tree.x, x)

    def test_dams_fits_each_tree_on_its_training_rows(self):
        X = np.repeat([[1., 0.], [3., 1.], [90., 0.], [900., 1.]], 12, axis=0)
        D = np.arange(len(X)) % 2
        y = (np.arange(len(X)) % 3 == 0).astype(float)
        gamma = np.ones((len(X), 2))
        a, b = np.split(np.arange(len(X)), 2)
        folds = [(t, v, gamma[t], gamma[v]) for t, v in [(a, b), (b, a)]]
        for kind in ('dast', 'mst'):
            with self.subTest(kind=kind), patch.object(seg, 'dams_score', wraps=seg.dams_score) as score:
                run = seg.run_dast_dams if kind == 'dast' else seg.run_mst_dams
                options = {'value_type_dast': 'dr', 'standardize_variance': True} if kind == 'dast' else {}
                final, *_ = run(X, D, y, gamma, [1, 2], min_leaf_size=1,
                                value_type_dams='dr', action_method='logistic', n_folds=2,
                                dams_folds=folds, standardize_logistic=True, **options)
                self.assertEqual(score.call_count, 4)
                def check(tree, rows):
                    np.testing.assert_array_equal(tree.x, rows)
                    z = StandardScaler().fit_transform(rows)
                    if kind == "dast":
                        np.testing.assert_array_equal(tree.variance_x, z)
                    np.testing.assert_array_equal(tree.action_x if kind == 'dast'
                                                  else tree.logistic_x, z)
                for call, (tr, va, _, _) in zip(score.call_args_list, (folds[0],)*2 + (folds[1],)*2):
                    check(call.kwargs['seg_model'], X[tr])
                    np.testing.assert_array_equal(call.kwargs['X_val'], X[va])
                check(final, X)

    def test_pruning_keeps_first_candidate_even_when_second_has_smaller_variance_cost(self):
        from mst import MSTree, MSTNode

        x = np.array([[0.], [0.], [100.], [100.], [0.], [0.], [1.], [1.]])
        d = np.arange(len(x)) % 2
        tree = MSTree(x, d, d, {}, min_leaf_size=1, max_depth=2)

        def make_node(indices):
            node = MSTNode(indices)
            node.value = 0.
            if len(indices) > 2:
                node.is_leaf = False
                node.left, node.right = map(make_node, np.split(indices, 2))
            return node

        tree.root = make_node(np.arange(len(x)))
        legacy = tree.copy()
        with patch.object(tree, '_compute_variance_after_pruning', side_effect=AssertionError):
            tree.prune_to_M(3)
        self.assertTrue(tree.root.left.is_leaf)
        self.assertFalse(tree.root.right.is_leaf)
        legacy.prune_to_M(3, legacy_variance_ties=True)
        self.assertTrue(legacy.root.right.is_leaf)

    def test_all_datasets_route_raw_features_to_das_and_mst(self):
        import run_sims as rs
        from data_utils import segmentation_scaler

        X = np.repeat([[2., 0.], [100., 1.], [60., 0.], [130., 1.]], 12, axis=0)
        D = np.arange(len(X)) % 2
        y = (np.arange(len(X)) % 3 == 0).astype(float)
        gamma = np.ones((len(X), 2))
        a, b = np.split(np.arange(len(X)), 2)
        folds = [(t, v, gamma[t], gamma[v]) for t, v in [(a, b), (b, a)]]
        for dataset in ('hillstrom', 'criteo', 'lazada'):
            with self.subTest(dataset=dataset), patch.object(rs, 'M_candidates', [1]), \
                 patch.object(rs, '_record_ope_scores'), \
                 patch.object(rs, 'run_dast_dams', wraps=rs.run_dast_dams) as das, \
                 patch.object(rs, 'fit_mst_fixed', wraps=rs.fit_mst_fixed) as mst, \
                 patch.object(rs, 'run_mst_dams', wraps=rs.run_mst_dams) as dams:
                rs._evaluate_algorithm_group(
                    ['dast-logistic-action', 'mst', 'mst-dams'], dataset=dataset, seed=3,
                    mu_model_type='linear', ope_mu_hparams=None, mu_pilot_models=None,
                    mu_pilot_oof=None, X_pilot=X, D_pilot=D, y_pilot=y, Gamma_pilot=gamma,
                    X_impl=X+500, D_impl=D, y_impl=y, segment_scaler=segmentation_scaler(dataset, X),
                    dams_folds=folds, mst_dams_folds=folds, n_folds_dams=2, value_type_dast='dr',
                    value_type_dams='dr', action_method='diff_in_means', min_leaf_size=2,
                    treatment_cost=0., save_offline_data=False,
                    mst_config={'max_depth': 1, 'min_leaf_size': 2},
                )
                for fn in (das, mst, dams):
                    np.testing.assert_array_equal(fn.call_args.args[0], X)
                    self.assertTrue(fn.call_args.kwargs['standardize_logistic'])
                self.assertTrue(das.call_args.kwargs['standardize_variance'])
                self.assertFalse(dams.call_args.kwargs['legacy_variance_ties'])
