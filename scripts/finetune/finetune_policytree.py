#!/usr/bin/env python3
"""Tune shared Policy Tree structure using held-out AIPW value at zero treatment cost."""
from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

if not __package__:
    # Support direct execution via python scripts/finetune/finetune_*.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from threadpoolctl import threadpool_limits

from cohort_split import validate_tuning_partition
from data_utils import DATASET_LOADERS, mu_loader_options
from experiment_progress import report
from tuning_parallel import add_jobs_argument, run_folds
from scripts.finetune.finetune_dast import _policy_splits, policy_values
from mu_hparams import (
    default_mu_hparams_path,
    load_hparams_payload,
    edit_hparams_payload,
)
from policytree import DEFAULT_POLICYTREE_CONFIG, predict_prepared_policytree, prepare_policytree


def positive_int_grid(raw):
    try:
        values = sorted({int(value) for value in raw.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers") from exc
    if min(values) < 1:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    return values


def _policytree_fold(fold, split, X, D, y, args, configs, *, progress):
    train, val = split
    seed = args.seed + fold
    start = (fold - 1) * len(configs)
    if progress is not None:
        progress(start, f"第 {fold}/{args.n_folds_dams} 折 · 拟合 GRF")
    X_train, X_val = X[train], X[val]
    prepared, gamma_val = prepare_policytree(
        X_train, y[train], D[train], X_val, seed=seed,
        validation_outcomes=(D[val], y[val]),
        binary_outcome=args.target in {"conversion", "visit", "response"},
    )
    scores = np.zeros(len(configs))
    for i, config in enumerate(configs):
        if progress is not None:
            progress(start + i, f"第 {fold}/{args.n_folds_dams} 折 · 候选 {i + 1}/{len(configs)}")
        action = predict_prepared_policytree(prepared, **config)
        scores[i] = policy_values(gamma_val, action, 0.0).sum()
    return scores


# Limit BLAS/OpenMP pools. The R forest still uses its explicit thread count.
@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--depth-grid", type=positive_int_grid, default="1,2,3")
    parser.add_argument("--split-step-grid", type=positive_int_grid, default="1,5,10")
    parser.add_argument(
        "--min-node-size-grid",
        type=positive_int_grid,
        default=[DEFAULT_POLICYTREE_CONFIG["min_node_size"]],
        help="Optional comma-separated leaf-size candidates. Defaults to the experiment value of 1.",
    )
    parser.add_argument("--n_folds_dams", "--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path)
    add_jobs_argument(parser)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.n_folds_dams < 2:
        parser.error("--folds must be at least 2")
    path = args.out_json or default_mu_hparams_path(args.dataset, args.target)
    payload = load_hparams_payload(path)
    if payload is None:
        parser.error(f"Missing hparams file {path}. Run python scripts/finetune/finetune_mu.py first.")
    validate_tuning_partition(payload, args.dataset, args.target)
    configs = [
        {"depth": depth, "search_depth": {1: None, 3: 2}.get(depth, 1),
         "split_step": step, "min_node_size": size}
        for depth, step, size in product(args.depth_grid, args.split_step_grid, args.min_node_size_grid)
    ]
    work = len(configs) * args.n_folds_dams

    def update(done, detail, complete=False):
        report("Policy Tree 调参", path, args.dataset, args.target, "policytree",
               done, work, detail, complete=complete)

    update(0, "加载调参集")
    X, y, D = DATASET_LOADERS[args.dataset](
        sample_frac=1.0, seed=args.seed, target_col=args.target, tuning=True,
        **mu_loader_options(args.dataset),
    )
    X, y, D = np.asarray(X), np.asarray(y, dtype=float), np.asarray(D, dtype=int)
    totals = np.zeros(len(configs))
    scores = run_folds(
        _policytree_fold, _policy_splits(X, D, y, args), X, D, y, args, configs, jobs=args.jobs,
        progress=update, units_per_fold=len(configs),
    )
    for fold_scores in scores:
        totals += fold_scores

    results = [{**config, "cv_score": float(total / len(y))} for config, total in zip(configs, totals)]
    best = min(results, key=lambda row: (
        -row["cv_score"], row["depth"], -row["min_node_size"], -row["split_step"],
    ))
    with edit_hparams_payload(path) as payload:
        payload.setdefault("policytree", {})["shared"] = {
            **best,
            "metric": "aipw_net_policy_value",
            "grid_results": results,
            "protocol": {"evaluation_mu": "grf", "raw_forest_inputs": True, "seed": args.seed, "folds": args.n_folds_dams,
                         "n_samples": len(y), "treatment_cost": 0.0},
        }
    update(work, f"选中 depth={best['depth']} · split_step={best['split_step']} · "
           f"min_node_size={best['min_node_size']}", complete=True)
    print(f"[finetune_policytree] selected {best} → {path}")


if __name__ == "__main__":
    main()
