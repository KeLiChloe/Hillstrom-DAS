"""Pair cost baselines without rewriting either input checkpoint."""
import unittest
from pathlib import Path

from refresh_experiment_figure import attach_zero_cost, zero_cost_sources


LOG = "dast-logistic-action"
DIM = "dast-dim-action"


def checkpoint(cost, algos, seeds):
    def row(seed):
        impl = {"customer_id": [1, 2], "D": [0, 1], "y": [1, 0],
                "actions": {k: [0, 1] for k in algos}}
        return dict(seed=seed, implementation=impl, **{k: {"dr": seed} for k in algos})

    return {"params": {"ALGO_LIST": algos, "treatment_cost": cost, "sample_frac": .1,
                       "ope_mu_hparams": {"max_depth": 2}},
            "results": [row(seed) for seed in seeds], "n_sims": len(seeds)}


class ZeroCostTests(unittest.TestCase):
    def setUp(self):
        self.sample = checkpoint(0, [DIM, "uniform_control", "other"], [2, 1])
        self.extra = checkpoint(0, [LOG], [1, 2])
        self.levels = [checkpoint(c, [DIM, LOG, "uniform_control"], seeds)
                       for c, seeds in [(.001, [2, 1]), (.002, [1])]]

    def test_pair_by_seed_and_align_unpublished_actions(self):
        row = self.sample["results"][1]
        row["_partial_group_result"] = True
        impl = row["implementation"]
        for field in ("customer_id", "D", "y"):
            impl[field].reverse()
        attach_zero_cost(self.levels, self.sample, self.extra, 1)
        self.assertEqual(len(self.levels), 3)
        for level in self.levels:
            self.assertEqual([r["seed"] for r in level["results"]], [1])
        zero = self.levels[0]["results"][0]
        self.assertNotIn("other", zero)
        self.assertEqual(list(zero["implementation"]["actions"][DIM]), [1, 0])
        self.assertEqual(zero["implementation"]["actions"][LOG], [0, 1])
        self.assertEqual(impl["customer_id"], [2, 1])

    def test_mismatch_and_insufficient_pairs(self):
        attach_zero_cost(self.levels, self.sample, self.extra, 2)
        self.assertEqual(len(self.levels), 2)
        self.assertEqual(self.levels[0]["n_sims"], 2)
        self.extra["results"][0]["implementation"]["D"].reverse()
        with self.assertRaisesRegex(ValueError, "D differs"):
            attach_zero_cost(self.levels, self.sample, self.extra, 1)
        self.sample["params"]["ope_mu_hparams"]["max_depth"] = 3
        with self.assertRaisesRegex(ValueError, "ope_mu_hparams"):
            attach_zero_cost(self.levels, self.sample, self.extra, 1)

    def test_full_sample_and_crossfit_path(self):
        sample = checkpoint(0, self.levels[0]["params"]["ALGO_LIST"], [1])
        attach_zero_cost(self.levels, sample, None, 1)
        self.assertEqual(self.levels[0]["params"]["treatment_cost"], 0)
        folder = Path("exp/criteo/conversion/linear/treatment_cost_with_fixed_0.10_sample_frac_0.50_pilot_frac_mu_crossfit_3")
        self.assertEqual(len(zero_cost_sources(folder)), 1)
        self.assertEqual(zero_cost_sources(folder)[0], Path(
            "exp/criteo/conversion/linear_mu_crossfit_3/sample_frac_with_fixed_0.50_pilot_frac/sample_frac_010.pkl"))
