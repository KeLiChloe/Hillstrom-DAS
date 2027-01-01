"""Check tree reuse, paired outputs and interrupted sweep recovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.experiments import run_splitting_ablation as sweep
import numpy as np
import pandas as pd


class SplittingSweepTests(unittest.TestCase):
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

    def test_partial_model_resume(self):
        args = SimpleNamespace(dataset="hillstrom", resume=1, jobs=2, cost=0.)
        runs = [(dict(mu_model_type=mu, target_col="conversion"), None) for mu in ("linear", "logistic")]
        jobs = [(args.dataset, 42, runs)]
        ids = {2: "two", 8: "eight"}

        def fake(ds, seed, params, levels, cost):
            return {m: [dict(cell=c, M=m, leaves=m, aipw=.1, root_aipw=.1)
                        for c in sweep.CELLS] for m in levels}

        with TemporaryDirectory() as temp, patch.object(sweep, "report"), \
                patch.object(sweep, "ProcessPoolExecutor", ThreadPoolExecutor), \
                patch.object(sweep, "run_model", side_effect=fake) as worker:
            outputs = {m: Path(temp) / str(m) for m in ids}
            for folder in outputs.values():
                (folder / "seeds" / "partial").mkdir(parents=True)
            saved = pd.DataFrame(fake(None, 42, None, [2], 0.)[2])
            saved.assign(seed=42, mu="linear", config_id="two").to_csv(
                outputs[2] / "seeds/partial/42_linear.csv", index=False)
            sweep.run(args, jobs, outputs, ids)
            self.assertEqual({c.args[2]["mu_model_type"]: c.args[3] for c in worker.call_args_list},
                             {"linear": [8], "logistic": [2, 8]})
            for folder in outputs.values():
                self.assertEqual(len(pd.read_csv(folder / "paired_values.csv")), 8)
            worker.reset_mock()
            sweep.run(args, jobs, outputs, ids)
            worker.assert_not_called()
            with self.assertRaises(ValueError):
                sweep.run(args, jobs, outputs, {2: "wrong", 8: "eight"})
