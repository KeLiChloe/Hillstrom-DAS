import json
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cohort_split import split_metadata
from scripts.finetune import finetune_dast, finetune_mst, finetune_policytree
from tuning_parallel import run_folds


def _check_fold(fold, data, *, progress):
    if data is None:
        raise ValueError("failed fold")
    return fold, data


class ParallelTuningTests(unittest.TestCase):
    def test_model_batch_uses_only_one_parallel_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts" / "finetune" / "run_finetune_dast.sh"
            script.parent.mkdir(parents=True)
            shutil.copy(Path(__file__).resolve().parents[1] / "scripts" / "finetune" / script.name, script)
            for module in ("mu_hparams.py", "cohort_split.py"):
                shutil.copy(Path(__file__).resolve().parents[1] / module, root / module)
            path = root / "hparams_jan" / "criteo" / "conversion.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"models": {"linear": {}, "logistic": {}}}))
            script.with_name("finetune_dast.py").write_text(
                "import sys, os\n"
                "models = sys.argv[sys.argv.index('--mu_model_types') + 1:]\n"
                "jobs = sys.argv[sys.argv.index('--jobs') + 1]\n"
                "assert '--logistic-action-only' in sys.argv\n"
                "print('fit', ','.join(models), jobs)\n"
                "sys.exit(int(os.getenv('FAIL_MODEL') in models))\n"
            )
            env = dict(os.environ, DATASET="criteo", TARGET="conversion", TUNE="logistic_action",
                       MU_MODEL_TYPE="", MU_MODEL_TYPES="linear logistic linear", JOBS="2", FAIL_MODEL="")
            def launch(**options):
                return subprocess.run(["bash", str(script)], env={**env, **options},
                                      text=True, capture_output=True)
            batch = launch()
            self.assertEqual(batch.returncode, 0, batch.stderr)
            self.assertCountEqual([row for row in batch.stdout.splitlines() if row.startswith("fit ")],
                                  ["fit linear,logistic 2"])
            self.assertIn("fit linear 2", launch(MU_MODEL_TYPE="linear").stdout)
            self.assertNotEqual(launch(FAIL_MODEL="linear").returncode, 0)
            self.assertNotEqual(launch(JOBS="0").returncode, 0)

    def test_order_progress_and_failure(self):
        updates = []
        tasks = [(2, 20), (1, 10)]
        self.assertEqual(run_folds(_check_fold, tasks, jobs=9, units_per_fold=3,
                                   progress=lambda n, detail: updates.append(n)), tasks)
        self.assertEqual(updates, [0, 3, 6])
        with self.assertRaisesRegex(ValueError, "failed fold"):
            run_folds(_check_fold, [(1, 10), (2, None)], jobs=2, progress=lambda *_: None)

    def compare_runs(self, module, options, section):
        rng = np.random.default_rng(42)
        X = rng.integers(0, 6, size=(240, 3)).astype(float)
        D = np.tile([0, 1], 120)
        y = (rng.random(len(D)) < np.where((X[:, 0] < 3) == D, 0.8, 0.2)).astype(float)
        initial = dict(target="conversion", data_split=split_metadata("hillstrom"),
                       models={"linear": {"params": {}}, "logistic": {"params": {"C": 0.1}}},
                       dast={"linear|dr|dr": {"min_leaf_size": 3, "status": "complete",
                            "protocol": dict(value_type_dast="dr", value_type_dams="dr", mu_model_type="linear")}})
        outputs = []
        with tempfile.TemporaryDirectory() as tmp:
            for jobs in (1, 2):
                path = Path(tmp) / f"{jobs}.json"
                path.write_text(json.dumps(initial))
                argv = [module.__file__, "--dataset", "hillstrom", "--target", "conversion",
                        "--out_json", str(path), "--jobs", str(jobs), *options]
                with patch.dict(module.DATASET_LOADERS, hillstrom=lambda **kwargs: (X, y, D)), \
                     patch.object(module, "report", return_value=None) as monitor, patch("sys.argv", argv):
                    module.main()
                self.assertTrue(monitor.call_args.kwargs["complete"])
                result = json.loads(path.read_text())
                self.assertEqual(result["models"], initial["models"])
                self.assertTrue(result[section])
                outputs.append(result)
        self.assertEqual(*outputs)

    def test_mst(self):
        self.compare_runs(finetune_mst, ["--folds", "2", "--leaf-grid", "2,5"], "mst")

    def test_logistic(self):
        self.compare_runs(finetune_dast, ["--n_folds_dams", "2", "--mu_model_type", "linear",
                                         "--value_type", "dr", "--logistic-action-only",
                                         "--M_candidates", "1,2,3"], "logistic_action")

    def test_dast_multiple_models(self):
        self.compare_runs(finetune_dast, ["--n_folds_dams", "2", "--mu_model_types",
                                         "linear", "logistic", "--value_type", "dr",
                                         "--leaf_grid", "3,5", "--M_candidates", "1,2"],
                          "dast_selection")

    def test_policytree(self):
        self.compare_runs(finetune_policytree, ["--folds", "2"], "policytree")


if __name__ == "__main__":
    unittest.main()
