"""Exercise dynamic dispatch without fitting models or starting native workers."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_sims as sims


class GroupSchedulerTests(unittest.TestCase):
    def test_mst_runs_independently_of_dams(self):
        names = [
            "mst-dams", "mst", "kmeans", "kmeans-dams", "dast-dr-action",
            "gmm", "gmm-dams", "clr", "clr-dams", "policytree",
        ]
        algorithms = [sims.DAMS_CLI_ALIASES.get(name, name) for name in names]
        self.assertEqual(sims._algorithm_groups(algorithms), [
            ["mst-dams"], ["mst"], ["kmeans", "kmeans_dams"], ["dast-dr-action"],
            ["gmm", "gmm_dams"], ["clr", "clr_dams"], ["policytree"],
        ])
        self.assertEqual(sims._algorithm_groups(["mst-dams", "kmeans_dams"]),
                         [["mst-dams"], ["kmeans_dams"]])

    def test_upgrade_unused_mst_preserves_other_parts(self):
        algorithms = ["mst-dams", "mst", "policytree"]
        with TemporaryDirectory() as directory, patch.object(sims, "ALGO_LIST", algorithms):
            output = Path(directory) / "sample.pkl"
            cache = output.parent / ".sample.old.groups"
            cache.mkdir()
            (cache / "1.1.part").touch()
            saved = dict(N_sim=2, dataset="lazada", group_cache_id="old",
                         algorithm_groups=[["mst-dams", "mst"], ["policytree"]])
            sims._pkl_dump(output, {"params": saved, "results": []})
            expected = dict(saved, algorithm_groups=sims._algorithm_groups(algorithms),
                            mst_standardize_logistic=True, mst_fixed_config={"max_depth": 2})
            data, _ = sims._load_experiment_checkpoint(str(output), expected.copy())
            self.assertEqual(data["params"]["algorithm_groups"],
                             [["mst-dams"], ["policytree"], ["mst"]])
            self.assertTrue((cache / "1.1.part").exists())
            (cache / "1.0.part").touch()
            with self.assertRaisesRegex(ValueError, "Cannot mix"):
                sims._load_experiment_checkpoint(str(output), expected.copy())

    def test_resume_keeps_saved_group_indices(self):
        algorithms = ["kmeans", "kmeans_dams", "policytree"]
        saved_groups = [[name] for name in algorithms]
        with TemporaryDirectory() as directory, patch.object(sims, "ALGO_LIST", algorithms):
            output = str(Path(directory) / "sample.pkl")
            params = {"N_sim": 30, "ALGO_LIST": algorithms, "algorithm_groups": saved_groups}
            sims._pkl_dump(output, {"params": params, "results": []})
            for requested_groups in (sims._algorithm_groups(algorithms), None):
                requested = dict(params, algorithm_groups=requested_groups)
                loaded, complete = sims._load_experiment_checkpoint(output, requested)
                self.assertFalse(complete)
                self.assertEqual(loaded["params"]["algorithm_groups"], saved_groups)

    def test_reassign_slot_and_resume_out_of_order(self):
        seeds = [71, 42, 90, 18]
        calls = []
        dispatches = []

        class Slot:
            def __init__(self, **kwargs):
                pass

            def submit(self, evaluate, group, path):
                seed = int(path.stem)
                calls.append((group[0], seed))
                future = Future()
                future.set_result(({"seed": seed, **{name: seed for name in group}}, {}))
                return future

            def shutdown(self, **kwargs):
                pass

        def wait(running, **kwargs):
            tasks = [(group[0], seed) for group, seed, _ in running.values()]
            dispatches.append(tasks)
            self.assertLessEqual(len(tasks), 2)
            self.assertLessEqual(sum(name == "policytree" for name, _ in tasks), 1)
            # Hold the first KMeans task until later seeds are paired.
            for future, (group, seed, _) in running.items():
                if group != ("kmeans", "kmeans_dams") or seed != seeds[0]:
                    return {future}, set()
            raise InterruptedError

        with (
            TemporaryDirectory() as directory,
            patch.object(sims, "ProcessPoolExecutor", Slot),
            patch.object(sims, "simulation_progress") as progress,
            patch.object(sims, "_prepare_simulation",
                         side_effect=lambda seed, **_: ({"common_time": seed / 100}, None)) as prepare,
        ):
            output = Path(directory) / "sample.pkl"
            data = {"results": [], "params": {
                "out_path": str(output), "dataset": "hillstrom", "seeds": [],
                "N_sim": len(seeds), "attempts_used": 0,
                "algorithm_groups": [["kmeans", "kmeans_dams"], ["policytree"]],
            }}
            options = dict(options={"save_offline_data": False}, jobs=2, seed_rng=None,
                           fixed_seeds=seeds, max_attempts=20, group_jobs=2, r_group_jobs=1)
            with patch.object(sims, "wait", wait), self.assertRaises(InterruptedError):
                sims._run_independent_groups(data, **options)

            self.assertIn([("kmeans", 71), ("kmeans", 42)], dispatches)
            self.assertIn({("kmeans", "kmeans_dams"): 2, ("policytree",): 0},
                          [call.kwargs["group_workers"] for call in progress.call_args_list])
            saved = sims._pkl_load(output)
            self.assertEqual(saved["params"]["seeds"], seeds[1:])
            before = len(calls)
            sims._run_independent_groups(saved, **options)
            self.assertEqual(calls[before:], [("kmeans", seeds[0])])
            self.assertEqual(prepare.call_count, len(seeds))
            self.assertEqual(progress.call_args.kwargs["group_workers"],
                             {("kmeans", "kmeans_dams"): 0, ("policytree",): 0})
            result = sims._pkl_load(output)
            self.assertEqual(result["params"]["seeds"], seeds)
            self.assertEqual(result["results"], [
                {"seed": seed, "kmeans": seed, "kmeans_dams": seed,
                 "policytree": seed, "common_time": seed / 100}
                for seed in seeds
            ])
