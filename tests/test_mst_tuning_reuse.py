import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import mst
from segmentation import _mst_candidate_thresholds, fit_mst_fixed


def tree_signature(node):
    signature = (node.value, node.indices.tolist())
    if node.is_leaf:
        return signature, node.segment_id
    return (signature, node.split_feature, node.split_threshold,
            tree_signature(node.left), tree_signature(node.right))


class MSTTuningReuseTests(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_depth_and_split_reuse_match_each_independent_fit(self):
        rng = np.random.default_rng(42)
        X = rng.integers(0, 7, size=(144, 3)).astype(float)
        D = np.tile([0, 1, 2], 48)
        y = (rng.random(len(X)) < np.where(X[:, 0] < 3, 0.05, 0.92)).astype(float)
        X_train, X_val = X[:108], X[108:]
        D_train, D_val = D[:108], D[108:]
        y_train, y_val = y[:108], y[108:]
        depths = (1, 2, 3)
        leaf_sizes = (2, 4)
        thresholds = _mst_candidate_thresholds(X_train)
        expected = {}

        with patch.object(mst, "compute_residual_value", wraps=mst.compute_residual_value) as fit:
            for leaf in leaf_sizes:
                for depth in depths:
                    tree, _ = fit_mst_fixed(
                        X_train, D_train, y_train, max_depth=depth, min_leaf_size=leaf,
                    )
                    expected[depth, leaf] = (
                        tree_signature(tree.root),
                        tree.validation_log_loss_sum(X_val, D_val, y_val),
                    )
            previous_calls = fit.call_count
            fit.reset_mock()

            cache = {}
            for leaf in leaf_sizes:
                full_tree = mst.MSTree(X_train, y_train, D_train, thresholds, leaf, max(depths))
                full_tree.build(split_loss_cache=cache)
                for depth in depths:
                    tree = full_tree.at_depth(depth)
                    self.assertEqual(
                        (tree_signature(tree.root), tree.validation_log_loss_sum(X_val, D_val, y_val)),
                        expected[depth, leaf],
                    )
            self.assertLess(fit.call_count, previous_calls)

    @threadpool_limits.wrap(limits=1)
    def test_scaling_uses_training_rows_and_keeps_raw_thresholds(self):
        X = np.repeat([10., 50., 100., 500.], 16)[:, None]
        D = np.arange(len(X)) % 2
        y = ((np.arange(len(X)) % 8) < np.where(X[:, 0] > 80, 7, 1)).astype(float)
        val = X + 100
        tree, labels = fit_mst_fixed(X, D, y, max_depth=1, min_leaf_size=2,
                                     standardize_logistic=True)
        np.testing.assert_allclose(tree.logistic_x, (X - X.mean()) / X.std())
        np.testing.assert_array_equal(tree.x, X)
        self.assertIn(tree.root.split_threshold, X[:, 0])
        np.testing.assert_array_equal(labels, tree.assign(X))
        with patch.object(tree.scaler, "transform", wraps=tree.scaler.transform) as transform:
            score = tree.at_depth(1).validation_log_loss_sum(val, D, y)
            self.assertTrue(np.isfinite(score))
            transform.assert_called_once_with(val)
        np.testing.assert_allclose(tree.scaler.mean_, X.mean(axis=0))
