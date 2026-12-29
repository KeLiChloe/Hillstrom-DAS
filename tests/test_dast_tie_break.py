import unittest
from unittest.mock import patch

import numpy as np

from dast import DASTree
from segmentation import run_dast_dams


class ReferenceTree(DASTree):
    _find_best_split = DASTree._find_best_split_reference


class TieBreakTests(unittest.TestCase):
    def test_across_leaves_wss_preserves_first_on_equal_score(self):
        for counts in ([2, 2, 4, 4], [4, 4, 4, 4]):
            x = np.repeat([0., 1., 100., 101.], counts)[:, None]
            d = np.arange(len(x)) % 2
            args = (x, d, d, np.ones((len(x), 2)), {0: [.5, 50., 100.5]}, 1, 'dr', 'gamma')
            for cls in (DASTree, ReferenceTree):
                original = cls(*args)
                original.build(3)
                self.assertFalse(original.root.left.is_leaf)
                tree = cls(*args, split_tie_break='wss')
                list(tree.iter_leaf_counts([1, 2, 3]))
                self.assertEqual(tree.root.split_threshold, 50.)
                self.assertEqual(tree.root.left.is_leaf, counts[0] < counts[2])
                across = tree.tie_stats()['across_leaves']
                self.assertEqual(across['exact'], dict(tie_count=1, candidate_counts=[2],
                                                      zero_gain_tie_count=1))
                self.assertEqual(across['first_wss_disagreements'], int(counts[0] < counts[2]))
                tree.build(2)
                self.assertEqual(tree.tie_stats()['across_leaves']['multi_candidate_steps'], 0)

    def test_within_leaf_matches_direct_wss(self):
        x = np.repeat([0., 1., 2., 2., 3., 5.], 2)[:, None]
        d = np.arange(len(x)) % 2
        for cls in (DASTree, ReferenceTree):
            for rule, expected in [('original', 3.), ('mixed', 3.), ('wss', 2.)]:
                tree = cls(x,d,d,np.ones((len(x),2)),{0:[0.,1.,2.,3.]},1,'dr','gamma',
                           split_tie_break=rule)
                tree.build(2)
                self.assertEqual(tree.root.split_threshold, expected)
                left, right = tree.root.left.indices, tree.root.right.indices
                def wss(z):
                    return np.square(z - z.mean(axis=0)).sum()
                self.assertAlmostEqual(tree._wss_drop(left, right),
                                       wss(x) - wss(x[left]) - wss(x[right]))

    def test_smaller_leaf_has_larger_wss_drop(self):
        x = np.repeat([0., 1., 100., 104.], [6, 6, 2, 2])[:, None]
        d = np.arange(len(x)) % 2
        for cls in (DASTree, ReferenceTree):
            tree = cls(x,d,d,np.ones((len(x),2)),{0:[.5,50.,102.]},1,'dr','gamma',
                       split_tie_break='wss')
            tree.build(3)
            self.assertTrue(tree.root.left.is_leaf)
            self.assertEqual(tree.root.right.split_threshold, 102.)
            self.assertEqual(tree.root.left.best_tie_score, 3.)
            self.assertEqual(tree.root.right.best_tie_score, 16.)

    def test_wss_resolves_near_ties_within_tolerance(self):
        x = np.repeat([0., 1., 100., 104.], [6, 6, 2, 2])[:, None]
        d = np.arange(len(x)) % 2
        for rule, gap, split_left in [
            ("original", 5e-10, True),
            ("wss", 5e-10, False),
            ("wss", 2e-9, True),
            ("mixed", 5e-10, False),
            ("mixed", 2e-9, True),
        ]:
            with self.subTest(rule=rule, gap=gap):
                tree = DASTree(x, d, d, np.ones((len(x), 2)), {0: [.5, 50., 102.]},
                               1, "dr", "gamma", split_tie_break=rule)
                search = tree._find_best_split

                def gains(node):
                    split, gain, value = search(node)
                    return split, (-1. - gap if len(node.indices) == 4 else -1.), value

                with patch.object(tree, "_find_best_split", side_effect=gains):
                    tree.build(3)
                self.assertEqual(not tree.root.left.is_leaf, split_left)
                stats = tree.tie_stats()["across_leaves"]
                self.assertEqual(stats["within_1e_9"]["tie_count"], int(gap <= 1e-9))
                self.assertEqual(stats["exact"]["tie_count"], 0)

    def test_mixed_uses_variance_reduction_across_leaves(self):
        x = np.repeat([0., 2., 100., 103.], [6, 6, 2, 2])[:, None]
        d = np.arange(len(x)) % 2
        for rule, split_left in (("wss", True), ("mixed", False)):
            tree = DASTree(x, d, d, np.ones((len(x), 2)), {0: [1., 50., 101.5]},
                           1, "dr", "gamma", split_tie_break=rule)
            tree.build(3)
            self.assertEqual(not tree.root.left.is_leaf, split_left)

    def test_covariate_variance_breaks_gain_tie(self):
        # The largest-scale feature separates baseline levels. Only the
        # second feature separates treatment effects. Arm 0 always wins.
        x = np.repeat([[0.,0.],[0.,1.],[100.,0.],[100.,1.]], 6, axis=0)
        d = np.arange(len(x)) % 3
        gamma = x[:, :1] + np.c_[np.zeros(len(x)), -np.ones(len(x)), -1-x[:,1]]
        args = (x, d, d, gamma, {0:[50.],1:[.5]}, 1, 'dr', 'gamma')
        for cls in (DASTree, ReferenceTree):
            tree = cls(*args)
            tree.build(2)
            self.assertEqual(tree.root.split_feature, 0)
            self.assertEqual(tree.tie_stats()['applied'], dict(
                tie_count=1, candidate_counts=[2], zero_gain_tie_count=1))
            tree.build(1)
            self.assertEqual(tree.tie_stats()['searched']['tie_count'], 0)

    def test_cache_and_tied_secondary_score(self):
        x = np.repeat(np.arange(16.), 2)[:,None]
        d = np.arange(len(x)) % 2
        tree = DASTree(x,d,d,np.ones((len(x),2)),{0:[7,3,11,1,5,9,13]},1,'dr','gamma')
        list(tree.iter_leaf_counts([1,2,3,4]))
        self.assertEqual(tree.root.split_threshold,7)
        self.assertEqual(tree.tie_stats()['searched']['candidate_counts'],[7,3,3])
        self.assertEqual(tree.tie_stats()['applied']['candidate_counts'],[7,3,3])

    def test_prefix_and_direct(self):
        for k in (2,3):
            rng = np.random.default_rng(k)
            x = rng.normal(size=(120,3))
            d = np.arange(len(x)) % k
            gamma = rng.normal(size=(len(x),k))
            gamma[:,0] += 10
            h = {j:np.linspace(-1,1,21) for j in range(3)}
            args = (x,d,d,gamma,h,1,'dr','gamma')
            fast, slow = [cls(*args, split_tie_break="wss")
                          for cls in (DASTree,ReferenceTree)]
            for tree in (fast,slow):
                tree.build(5)
            np.testing.assert_array_equal(fast.assign(x),slow.assign(x))
            self.assertEqual(fast.tie_stats(),slow.tie_stats())
            self.assertGreater(fast.tie_stats()['applied']['candidate_counts'][0],8)

    def test_nonzero_tie_and_folds(self):
        x = np.repeat(np.arange(4.), 30)
        d = np.arange(len(x)) % 2
        gamma = np.c_[x<2,x>=2].astype(float)
        x = np.c_[x,x]
        with patch('segmentation.DASTree', wraps=DASTree) as factory:
            tree, _, _, _ = run_dast_dams(x,d,d,gamma,[1,2],1,'dr','dr','gamma',5,
                                         split_tie_break='wss')
        self.assertEqual(len(factory.call_args_list),6)
        self.assertTrue(all(call.kwargs['split_tie_break'] == 'wss' for call in factory.call_args_list))
        self.assertEqual(len(tree.dams_fold_tie_stats),5)
        for stats in tree.dams_fold_tie_stats + [tree.tie_stats()]:
            self.assertEqual(stats['applied'], dict(tie_count=1,candidate_counts=[2],
                                                    zero_gain_tie_count=0))
