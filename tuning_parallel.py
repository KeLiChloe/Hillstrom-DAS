"""Bounded process parallelism for independent outer CV folds."""
from __future__ import annotations

from joblib import Parallel, delayed, parallel_config


def add_jobs_argument(parser):
    parser.add_argument("--jobs", type=int, default=1,
                        help="Parallel outer CV folds (default 1, capped at the fold count)")


def _evaluate(worker, task, shared):
    fold, data = task
    return fold, worker(fold, data, *shared, progress=None)


def run_folds(worker, tasks, *shared, jobs, progress, units_per_fold=1):
    """Report completions immediately but always return scores in original fold order."""
    tasks = list(tasks)
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    workers = min(jobs, len(tasks))
    if workers <= 1:
        return [worker(fold, data, *shared, progress=progress) for fold, data in tasks]

    # Fresh interpreters keep embedded R and native thread pools isolated. Large
    # input arrays are shared read-only by joblib, never fitted models or R objects.
    progress(0, f"{workers} workers · 0/{len(tasks)} 折完成")
    scores = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
            delayed(_evaluate)(worker, task, shared) for task in tasks
        )
        for fold, result in results:
            scores[fold] = result
            progress(len(scores) * units_per_fold, f"{workers} workers · {len(scores)}/{len(tasks)} 折完成（第 {fold} 折）")
    return [scores[fold] for fold, _ in tasks]
