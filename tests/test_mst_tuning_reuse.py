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
