"""Regression tests against the original exhaustive DAST split search."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from dast import DASTNode, DASTree
from dast_prefix import SplitStats
from estimation import estimate_segment_policy


class ReferenceTree(DASTree):
    _find_best_split = DASTree._find_best_split_reference


class PrefixTests(unittest.TestCase):
    def test_positive_zero_and_negative_gains_are_allowed(self):
        x = np.arange(4, dtype=float)[:, None]
        d = np.array([0, 1, 0, 1])
        y = np.array([1., 0., 0., 1.])
        # DiM selects arm 0 at the root and left, arm 1 on the right.
        for cls, right_value in product((DASTree, ReferenceTree), (0., 1., 2.)):
            gamma = np.tile([1., right_value], (4, 1))
            args = (x, y, d, gamma, {0: [1.5]}, 1, "dr", "diff_in_means")
            tree = cls(*args)
            tree.build(2)
            self.assertEqual(len(tree.leaf_nodes), 2)
            counts = [len(tree.leaf_nodes) for _ in tree.iter_leaf_counts([1, 2])]
            self.assertEqual(counts, [1, 2])

    def compare_trees(self, *args):
        fast, ref = DASTree(*args), ReferenceTree(*args)
        targets = [5, 1, 2, 3, 5]
        for m, expected in zip(fast.iter_leaf_counts(targets), ref.iter_leaf_counts(targets)):
            self.assertEqual(m, expected)
            self.assertEqual(len(fast.leaf_nodes), len(ref.leaf_nodes))
            stack = [(fast.root, ref.root)]
            while stack:
                a, b = stack.pop()
                np.testing.assert_array_equal(a.indices, b.indices)
                self.assertEqual(a.value, b.value)
                self.assertEqual(a.segment_id, b.segment_id)
                self.assertEqual(a.split_feature, b.split_feature)
                self.assertEqual(a.split_threshold, b.split_threshold)
                if not b.is_leaf:
                    stack.extend([(a.left, b.left), (a.right, b.right)])
            np.testing.assert_array_equal(fast.assign(fast.x), ref.assign(fast.x))

    def test_candidate_values_and_growth(self):
        for k, method, value, cost in product(
            [2, 3], ["diff_in_means", "gamma"], ["dr", "hybrid"], [0., .125]
        ):
            with self.subTest(k=k, method=method, value=value, cost=cost):
                rng = np.random.default_rng(42 + k)
                n = 180
                x = rng.integers(0, 15, (n, 4)).astype(float)
                x[:, 0] = 1
                d = rng.permutation(np.arange(n) % k)
                y = rng.normal(size=n) if cost else rng.integers(2, size=n)
                gamma = rng.normal(size=(n, k))
                h = {j: [9., -1., 5., 5.5, 4., 15., 3., 12., 1., 7.] for j in range(4)}
                args = (x, y, d, gamma, h, 3, value, method, cost)
                tree = DASTree(*args)
                rows = rng.permutation(n)[:120]
                stats = SplitStats(tree, rows)
                for j in h:
                    expected = []
                    for t in h[j]:
                        mask = x[rows, j] <= t
                        left, right = rows[mask], rows[~mask]
                        if tree._check_leaf_constraints(left) and tree._check_leaf_constraints(right):
                            total = tree._compute_node_value(left) + tree._compute_node_value(right)
                            expected.append((t, total))
                    np.testing.assert_allclose(list(stats.candidates(j)), expected, atol=1e-12)
                self.compare_trees(*args)

    def test_many_ties_and_admissibility(self):
        x = np.arange(96.).reshape(-1, 1)
        x = np.c_[x, x, x % 9, x % 7]
        d = np.arange(len(x)) % 2
        h = {j: np.arange(95, -1, -1) for j in range(4)}
        for method in ["diff_in_means", "gamma"]:
            self.compare_trees(x, d, d, np.ones((96, 2)), h, 2, "dr", method, .5)
        tree = DASTree(x, d, d, np.ones((96, 2)), h, 25, "dr", "gamma")
        with self.assertWarns(UserWarning):
            tree.build(2)
        self.assertEqual(len(tree.leaf_nodes), 1)

    def test_cost_boundary_and_near_equal_gain(self):
        x = np.repeat(np.arange(20.), 4)[:, None]
        d = np.arange(len(x)) % 2
        y = np.tile([0., 1., 0., 0.], 20)
        y[:4] = 1.
        h = {0: np.arange(19.)}
        gamma = np.tile([0., 1.], (len(x), 1))
        for cost in [.5, np.nextafter(.5, 0), np.nextafter(.5, 1)]:
            self.compare_trees(x, y, d, gamma, h, 1, "dr", "diff_in_means", cost)

        # All admissible root cuts choose 0 on the left and 1 on the
        # right. Only the very first cut misses the bonus at index 4.
        y = np.where(x[:, 0] < 10, 1 - d, d)
        for scale in [1e-9, np.nextafter(1e-9, 0), 1.01e-9]:
            gamma = np.zeros((len(x), 2))
            gamma[4, 0] = scale
            args = (x, y, d, gamma, h, 1, "dr", "diff_in_means")
            self.compare_trees(*args)
            split, gain, _ = DASTree(*args)._find_best_split(DASTNode(np.arange(len(x))))
            self.assertEqual(split[1], 9.)
            self.assertEqual(gain, -scale if scale <= 1e-9 else 0.)

    def test_logistic_preserves_subset_fits(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(144, 2))
        y = rng.integers(2, size=144)
        d = np.arange(144) % 2
        h = {0: [-.5, 0., .5], 1: [0.]}
        self.compare_trees(x, y, d, rng.normal(size=(144, 2)), h, 2, "hybrid", "logistic", .03)

    def test_logistic_duplicate_cuts_reuse_actions_without_losing_ties(self):
        x = np.repeat([0., 5.], 16)[:, None]
        d = np.arange(32) % 2
        y = np.r_[d[:16], 1 - d[16:]].astype(float)
        gamma = np.zeros((32, 2))
        tree = DASTree(x, y, d, gamma, {0: [3., 1., 2., 1.]}, 2, "dr", "logistic")
        with patch.object(tree, "_get_node_action", wraps=tree._get_node_action) as fit:
            tree.build(2)
            self.assertEqual(tree.root.best_candidate_count, 4)
            self.assertEqual(tree.root.split_threshold, 3.)
            np.testing.assert_array_equal(tree.logistic_leaf_actions(), [1, 0])
            self.assertEqual(fit.call_count, 3)  # root and two distinct children
        self.assertIsNone(tree._design)

    def test_logistic_actions_match_refit_after_segment_renumbering(self):
        rng = np.random.default_rng(77)
        x = rng.normal(size=(144, 2))
        y = rng.integers(2, size=len(x)).astype(float)
        d = np.arange(len(x)) % 3
        gamma = rng.normal(size=(len(x), 3))
        h = {0: [0., -.4, .4], 1: [-.5, 0., .5]}
        tree = DASTree(x, y, d, gamma, h, 1, "hybrid", "logistic", .01,
                       logistic_action_c=.1, standardize_logistic=True)
        for _ in tree.iter_leaf_counts([1, 2, 3, 4]):
            expected = estimate_segment_policy(
                tree.action_x, y, d, tree.assign(x), method="logistic",
                Gamma=gamma, treatment_cost=.01, logistic_action_c=.1,
            )
            self.assertTrue(tree.can_reuse_logistic_actions())
            np.testing.assert_array_equal(tree.logistic_leaf_actions(), expected)
        self.assertIsNone(tree._design)

    def test_bin_cache_lifetime(self):
        x = np.arange(64.)[:, None]
        d = np.arange(64) % 2
        tree = DASTree(x, d, d, np.ones((64, 2)), {0: np.arange(63)}, 2, "dr", "gamma")
        for m in tree.iter_leaf_counts([2, 3]):
            if m == 2:
                bins = tree._bins[0]
            self.assertIs(tree._bins[0], bins)
        self.assertIsNone(tree._bins)
        tree.build(3)
        self.assertIsNone(tree._bins)

    def test_low_precision_fallback(self):
        x = np.arange(16.)[:, None]
        d = np.arange(16) % 2
        tree = DASTree(x.astype(np.float32), d, d, np.ones((16, 2)), {0: [7]}, 2, "dr", "gamma")
        with patch.object(tree, "_find_best_split_reference",
                          wraps=tree._find_best_split_reference) as search:
            tree.build(2)
            search.assert_called_once()

    def test_prefix_does_not_rescore_every_cut(self):
        x = np.arange(200.)[:, None]
        d = np.arange(200) % 2
        tree = DASTree(x, d, d, np.ones((200, 2)), {0: np.arange(199)}, 1, "dr", "diff_in_means")
        with patch.object(tree, "_compute_node_value", wraps=tree._compute_node_value) as score:
            tree._find_best_split(DASTNode(np.arange(200)))
            self.assertEqual(score.call_count, 3)


if __name__ == "__main__":
    unittest.main()
