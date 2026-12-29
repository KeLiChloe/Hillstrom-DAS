import unittest
from unittest.mock import patch

import numpy as np

from dast import DASTree
from segmentation import run_dast_dams


class ReferenceTree(DASTree):
    _find_best_split = DASTree._find_best_split_reference


class TieBreakTests(unittest.TestCase):
    def test_across_leaves_exact_tie_preserves_first_leaf(self):
        for counts in ([2, 2, 4, 4], [4, 4, 4, 4]):
            x = np.repeat([0., 1., 100., 101.], counts)[:, None]
            d = np.arange(len(x)) % 2
            args = (x, d, d, np.ones((len(x), 2)), {0: [.5, 50., 100.5]}, 1, 'dr', 'gamma')
            for cls in (DASTree, ReferenceTree):
                tree = cls(*args)
                list(tree.iter_leaf_counts([1, 2, 3]))
                self.assertEqual(tree.root.split_threshold, 50.)
                self.assertFalse(tree.root.left.is_leaf)
                self.assertTrue(tree.root.right.is_leaf)
                across = tree.tie_stats()['across_leaves']
                self.assertEqual(across['exact'], dict(tie_count=1, candidate_counts=[2],
                                                      zero_gain_tie_count=1))
                tree.build(2)
                self.assertEqual(tree.tie_stats()['across_leaves']['multi_candidate_steps'], 0)

    def test_within_leaf_uses_original_sample_variance(self):
        x = np.repeat([0., 1., 2., 2., 3., 5.], 2)[:, None]
        d = np.arange(len(x)) % 2
        for cls in (DASTree, ReferenceTree):
            tree = cls(x, d, d, np.ones((len(x), 2)), {0: [0., 1., 2., 3.]}, 1, 'dr', 'gamma')
            tree.build(2)
            self.assertEqual(tree.root.split_threshold, 3.)

    def test_across_leaves_near_tie_still_uses_largest_exact_gain(self):
        x = np.repeat([0., 1., 100., 104.], [6, 6, 2, 2])[:, None]
        d = np.arange(len(x)) % 2
        tree = DASTree(x, d, d, np.ones((len(x), 2)), {0: [.5, 50., 102.]},
                      1, "dr", "gamma")
        search = tree._find_best_split

        def gains(node):
            split, _, value = search(node)
            return split, (-1. - 5e-10 if len(node.indices) == 12 else -1.), value

        with patch.object(tree, "_find_best_split", side_effect=gains):
            tree.build(3)
        self.assertTrue(tree.root.left.is_leaf)
        self.assertFalse(tree.root.right.is_leaf)
        stats = tree.tie_stats()["across_leaves"]
        self.assertEqual(stats["within_1e_9"]["tie_count"], 1)
        self.assertEqual(stats["exact"]["tie_count"], 0)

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
            fast, slow = [cls(*args)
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
        from sklearn.model_selection import KFold

        folds = [(tr, val, gamma[tr], gamma[val])
                 for tr, val in KFold(5, shuffle=True, random_state=0).split(x)]
        with patch('segmentation.DASTree', wraps=DASTree) as factory:
            tree, _, _, _ = run_dast_dams(x,d,d,gamma,[1,2],1,'dr','dr','gamma',5,
                                         dams_folds=folds)
        self.assertEqual(len(factory.call_args_list),6)
        self.assertEqual(len(tree.dams_fold_tie_stats),5)
        for stats in tree.dams_fold_tie_stats + [tree.tie_stats()]:
            self.assertEqual(stats['applied'], dict(tie_count=1,candidate_counts=[2],
                                                    zero_gain_tie_count=0))
