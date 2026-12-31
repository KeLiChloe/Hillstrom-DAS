"""Cost-sweep reuse must preserve policy decisions, folds and evaluation precision."""
from contextlib import redirect_stdout
import io
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import estimation
import run_sims as sims
from dast import DASTree
from shared_fits import shared_fits


class TreatmentCostCacheTests(unittest.TestCase):
    def test_logistic_and_fallback_ties(self):
        choose = estimation._logistic_action_from_scores
        binary = np.arange(2)
        self.assertEqual(choose((4, {1: .5}), binary, .125), 0)
        self.assertEqual(choose((4, {1: .5}), binary, np.nextafter(.125, 0.)), 1)
        self.assertEqual(choose((4, {1: .5}), binary, np.nextafter(.125, 1.)), 0)
        self.assertEqual(choose((None, {0: .125, 1: .25}), binary, .125), 0)
        self.assertEqual(choose((None, {0: .125, 1: -np.inf}), binary, 0.), 0)
        self.assertEqual(choose((4, {1: .5, 2: .5}), np.arange(3), .125), 0)
        self.assertEqual(choose((4, {1: .5, 2: .5}), np.arange(3), .1), 1)

    def test_only_observed_actions_are_eligible(self):
        # Only treatment, only control, two tied treatments, all arms tied.
        D = np.array([1, 1, 0, 0, 2, 1, 0, 1, 2])
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
        for method in ("diff_in_means", "logistic"):
            for cost in (0., .125):
                for n in (4, 9):
                    actual = estimation.estimate_segment_policy(
                        np.zeros((n, 1)), np.zeros(n), D[:n], labels[:n], method,
                        treatment_cost=cost)
                    np.testing.assert_array_equal(actual, [1, 0] if n == 4 else [1, 0, 1, 0])

    def test_shared_fit_reprices_the_root_and_children(self):
        for k in (2, 3):
            X = np.repeat(np.arange(4.), 30)[:, None]
            D = np.arange(len(X)) % k
            y = (D == 1).astype(float)
            gamma = np.eye(k)[D]
            def build(cost, c=.1):
                tree = DASTree(X, y, D, gamma, {0: [1.5, .5, 2.5]}, 1, "dr", "logistic",
                                cost, logistic_action_c=c, standardize_logistic=True)
                tree.build(2)
                return (tree.root.action, tree.root.split_actions, tree.root.split_threshold,
                        tree.root.left.indices.tolist(), tree.root.right.indices.tolist(),
                        tree.root.value, tree.tie_stats())
            expected = build(1.)
            with TemporaryDirectory() as root, patch.dict(os.environ, {"DAS_COST_SWEEP": "1"}), \
                    shared_fits(root, "example", "conversion", 17):
                original = build(0.)
                self.assertNotEqual(original[:2], expected[:2])
                with patch.object(estimation, "_fit_logistic_or_fallback", side_effect=AssertionError):
                    self.assertEqual(build(1.), expected)
                with patch.object(estimation, "_fit_logistic_or_fallback",
                                  wraps=estimation._fit_logistic_or_fallback) as fit:
                    build(1., c=1.)
                    self.assertGreater(fit.call_count, 0)

    def test_seed_results_and_split_trace_across_costs(self):
        rng = np.random.default_rng(128)
        X = rng.integers(0, 4, (360, 3)).astype(float)
        D = rng.permutation(np.arange(len(X)) % 3)
        y = (rng.random(len(X)) < .25 + .35 * (D == 1)).astype(float)
        split = DASTree._find_best_split
        def trace(tree, node):
            choice, gain, parent = split(tree, node)
            records.append((choice, gain, parent))
            return choice, gain, parent

        def run(cost, cache_dir, model="linear"):
            records.clear()
            row = sims.run_single_experiment(
                1., .6, .7, "hillstrom", "conversion", model, "hybrid", "hybrid",
                17, "diff_in_means", n_folds_dams=2, min_leaf_size=2, logistic_action_c=.01,
                treatment_cost=cost, fit_cache_dir=cache_dir)
            common = row.pop("common_time")
            for key, block in row.items():
                if key not in ("seed", "implementation"):
                    self.assertGreaterEqual(block.pop("time"), 0.)
            return (row, list(records)), common

        records = []
        groups = ["uniform", "dast-logistic-action", "dast-dim-action", "dast-dr-action"]
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()), \
                patch.dict(os.environ, {"DAS_COST_SWEEP": "1"}), \
                patch.object(sims, "ALGO_LIST", groups), patch.object(sims, "M_candidates", (1, 2, 3)), \
                patch.dict(sims.DATASET_LOADERS, {"hillstrom": lambda **kw: (X, y, D)}), \
                patch.object(DASTree, "_find_best_split", trace):
            a, _ = run(.01, None)
            b, _ = run(.45, None)
            with patch.object(sims, "_prepare_scores", wraps=sims._prepare_scores) as prepare:
                cold, first = run(.01, root)
                warm, second = run(.45, root)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(first, second)
                np.testing.assert_equal(cold, a)
                np.testing.assert_equal(warm, b)
                run(.45, root, "logistic")
                self.assertEqual(prepare.call_count, 2)
                X[0, 0] += 1
                run(.45, root)
                self.assertEqual(prepare.call_count, 3)
