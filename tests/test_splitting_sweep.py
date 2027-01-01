"""Check tree reuse, paired outputs and interrupted sweep recovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.ablation import run_splitting_ablation as sweep
import numpy as np
import pandas as pd


class SplittingSweepTests(unittest.TestCase):
    def test_fraction_and_cost_directories(self):
        root = Path("exp") / "ablation" / "decision_aware_splitting" / "lazada"
        for fraction, tag in [(.25, "025"), (.5, "050"), (.125, "012.5")]:
            self.assertEqual(
                sweep.output_folder(Path("exp"), "lazada", fraction, 4, .0035),
                root / f"sample_frac_{tag}" / "M4" / "cost_0.0035",
            )
        for invalid in [0, .0001, 25]:
            with self.assertRaises(ValueError):
                sweep.sample_tag(invalid)

    def test_single_and_multiple_levels_agree(self):
        rng = np.random.default_rng(42)
        raw = (rng.normal(size=(500, 3)), rng.integers(2, size=500), rng.integers(2, size=500))
        params = dict(mu_model_type="linear", ope_mu_hparams={}, pilot_frac=.5,
                      target_col="response", n_folds_dams=2, min_leaf_size=10, value_type="dr")
        with patch.object(sweep.fm.seg, "prepare_dams_fold_scores",
                          wraps=sweep.fm.seg.prepare_dams_fold_scores) as folds:
            batch = sweep.fit_levels(raw, params, [2, 4, 8], 0.)
            self.assertEqual(folds.call_count, 1)
        for m, rows in batch.items():
            self.assertEqual(rows, sweep.fit_levels(raw, params, [m], 0.)[m])
            self.assertEqual({row["cell"] for row in rows}, set("ABCD"))

    def test_cost_batch_matches_independent_fits(self):
        for k, mode in [(2, "dr"), (3, "hybrid")]:
            rng = np.random.default_rng(42)
            raw = (rng.normal(size=(500, 3)), rng.integers(2, size=500), rng.integers(k, size=500))
            params = dict(mu_model_type="linear", ope_mu_hparams={}, pilot_frac=.5,
                          target_col="response", n_folds_dams=2, min_leaf_size=5, value_type=mode)
            requested = {.05: [8], 0.: [2, 4], .1: [1, 4, 8]}
            with patch.object(sweep, "make_tree", wraps=sweep.make_tree) as trees, \
                    patch.object(sweep.fm.seg, "prepare_dams_fold_scores",
                                 wraps=sweep.fm.seg.prepare_dams_fold_scores) as folds:
                batch = sweep.fit_costs(raw, params, requested)
                self.assertEqual(folds.call_count, 1)
                # Two folds plus the full pilot. One predictive tree and one DAS per cost.
                self.assertEqual(trees.call_count, 3 * (1 + len(requested)))
                self.assertEqual(sum(call.args[0] is sweep.PredictiveSplitTree
                                     for call in trees.call_args_list), 3)
            expected = {(cost, m): rows for cost, levels in requested.items()
                        for m, rows in sweep.fit_levels(raw, params, levels, cost).items()}
            self.assertEqual(batch, expected)

    def test_invalid_checkpoint_rejected(self):
        frame = pd.DataFrame([dict(seed=42, mu="linear", config_id="abc", cell=c, M=8,
                                   leaves=7, aipw=.3, root_aipw=.25) for c in sweep.CELLS])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "42.csv"
            for bad in (frame.drop(columns="aipw"), frame.assign(aipw=np.inf),
                        frame.assign(M=7), frame.assign(leaves=9),
                        frame.assign(root_aipw=[.25, .25, .25, .2])):
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    sweep.read_checkpoint(path, 42, ["linear"], "abc", fixed_m=8)

    def test_resume_cannot_shrink_summary(self):
        args = SimpleNamespace(dataset="hillstrom", resume=1, jobs=1)
        jobs = [("hillstrom", 42, [({"mu_model_type": "linear"}, None)])]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "paired_values.csv"
            data = "seed,mu\n42,linear\n43,linear\n"
            path.write_text(data)
            with self.assertRaisesRegex(ValueError, "drop saved seeds"):
                sweep.run(args, jobs, {(0., 8): path.parent}, {(0., 8): "abc"})
            self.assertEqual(path.read_text(), data)

    def test_strict_cost_tie_and_cost_order(self):
        X = np.zeros((8, 1))
        y = np.array([0., 0., 0., 1., 0., 0., 1., 1.])
        D = np.repeat([0, 1], 4)
        params = dict(min_leaf_size=1, value_type="dr")
        for costs in [(.25, .125, 0.), (0., .125, .25)]:
            targets = {cost: ([1], [1]) for cost in costs}
            values = list(sweep.policies(X, D, y, np.zeros((8, 2)), params, X, targets))
            self.assertEqual(len(values), 6)
            for cost, _, _, _, actions, _ in values:
                self.assertEqual(actions.tolist(), [int(cost < .25)])

    def test_partial_model_resume(self):
        args = SimpleNamespace(dataset="hillstrom", resume=1, jobs=2, cost=0.)
        runs = [(dict(mu_model_type=mu, target_col="conversion"), None) for mu in ("linear", "logistic")]
        jobs = [(args.dataset, 42, runs)]
        ids = {(0., 2): "two", (0., 8): "eight", (.01, 8): "paid"}

        def fake(ds, seed, params, requested):
            return {(cost, m): [dict(cell=c, M=m, leaves=m, aipw=.1 - cost, root_aipw=.1)
                        for c in sweep.CELLS] for cost, levels in requested.items() for m in levels}

        with TemporaryDirectory() as temp, patch.object(sweep, "report"), \
                patch.object(sweep, "ProcessPoolExecutor", ThreadPoolExecutor), \
                patch.object(sweep, "run_model", side_effect=fake) as worker:
            outputs = {key: Path(temp) / name for key, name in ids.items()}
            for folder in outputs.values():
                (folder / "seeds" / "partial").mkdir(parents=True)
            saved = pd.DataFrame(fake(None, 42, None, {0.: [2]})[0., 2])
            saved.assign(seed=42, mu="linear", config_id="two").to_csv(
                outputs[0., 2] / "seeds/partial/42_linear.csv", index=False)
            sweep.run(args, jobs, outputs, ids)
            self.assertEqual({c.args[2]["mu_model_type"]: c.args[3] for c in worker.call_args_list},
                             {"linear": {0.: [8], .01: [8]}, "logistic": {0.: [2, 8], .01: [8]}})
            for folder in outputs.values():
                self.assertEqual(len(pd.read_csv(folder / "paired_values.csv")), 8)
            worker.reset_mock()
            sweep.run(args, jobs, outputs, ids)
            worker.assert_not_called()
            # A missing cost must not trigger the two completed zero-cost levels.
            (outputs[.01, 8] / "seeds/42.csv").unlink()
            sweep.run(args, jobs, outputs, ids)
            self.assertEqual(worker.call_count, 2)
            for call in worker.call_args_list:
                self.assertEqual(call.args[3], {.01: [8]})
            with self.assertRaises(ValueError):
                sweep.run(args, jobs, outputs, {**ids, (0., 2): "wrong"})
