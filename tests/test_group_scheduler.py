"""Exercise dynamic dispatch without fitting models or starting native workers."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_sims as sims


class GroupSchedulerTests(unittest.TestCase):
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
                future.set_result(({"seed": seed, group[0]: seed}, {}))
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
                if group != ("kmeans",) or seed != seeds[0]:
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
                "algorithm_groups": [["kmeans"], ["policytree"]],
            }}
            options = dict(options={"save_offline_data": False}, jobs=2, seed_rng=None,
                           fixed_seeds=seeds, max_attempts=20, group_jobs=2, r_group_jobs=1)
            with patch.object(sims, "wait", wait), self.assertRaises(InterruptedError):
                sims._run_independent_groups(data, **options)

            self.assertIn([("kmeans", 71), ("kmeans", 42)], dispatches)
            self.assertIn({("kmeans",): 2, ("policytree",): 0},
                          [call.kwargs["group_workers"] for call in progress.call_args_list])
            saved = sims._pkl_load(output)
            self.assertEqual(saved["params"]["seeds"], seeds[1:])
            before = len(calls)
            sims._run_independent_groups(saved, **options)
            self.assertEqual(calls[before:], [("kmeans", seeds[0])])
            self.assertEqual(prepare.call_count, len(seeds))
            self.assertEqual(progress.call_args.kwargs["group_workers"],
                             {("kmeans",): 0, ("policytree",): 0})
            result = sims._pkl_load(output)
            self.assertEqual(result["params"]["seeds"], seeds)
            self.assertEqual(result["results"], [
                {"seed": seed, "kmeans": seed, "policytree": seed, "common_time": seed / 100}
                for seed in seeds
            ])
