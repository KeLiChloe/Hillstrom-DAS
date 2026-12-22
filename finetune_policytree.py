#!/usr/bin/env python3
"""Tune Policy Tree on the separate tuning pool using held-out AIPW policy value."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from cohort_split import validate_tuning_partition
from data_utils import DATASET_LOADERS
from experiment_progress import report
from finetune_dast import policy_folds, policy_values
from mu_hparams import (
    default_mu_hparams_path,
    load_hparams_payload,
    policytree_cost_key,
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
    parser.add_argument("--treatment_cost", type=float, default=0.0)
    parser.add_argument("--n_folds_dams", "--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path)
    args = parser.parse_args()
    if args.n_folds_dams < 2:
        parser.error("--folds must be at least 2")
    if not np.isfinite(args.treatment_cost) or args.treatment_cost < 0:
        parser.error("--treatment_cost must be finite and nonnegative")

    # A common evaluation nuisance model gives one tuning result per dataset,
    # target and cost, regardless of which outcome model an experiment uses.
    args.mu_model_type = "linear"
    path = args.out_json or default_mu_hparams_path(args.dataset, args.target)
    payload = load_hparams_payload(path)
    if payload is None:
        parser.error(f"Missing hparams file {path}. Run finetune_mu.py first.")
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
    )
    X, y, D = np.asarray(X), np.asarray(y, dtype=float), np.asarray(D, dtype=int)
    totals = np.zeros(len(configs))
    for fold, train, val, _, gamma_val in policy_folds(X, D, y, args, None):
        start = (fold - 1) * len(configs)
        update(start, f"第 {fold}/{args.n_folds_dams} 折 · 拟合 GRF")
        prepared = prepare_policytree(
            X[train], y[train], D[train], X[val], treatment_cost=args.treatment_cost,
            seed=args.seed + fold,
        )
        for i, config in enumerate(configs):
            update(start + i, f"第 {fold}/{args.n_folds_dams} 折 · 候选 {i + 1}/{len(configs)}")
            action = predict_prepared_policytree(prepared, **config)
            totals[i] += policy_values(gamma_val, action, args.treatment_cost).sum()
        del prepared

    results = [{**config, "cv_score": float(total / len(y))} for config, total in zip(configs, totals)]
    best = min(results, key=lambda row: (
        -row["cv_score"], row["depth"], -row["min_node_size"], -row["split_step"],
    ))
    with edit_hparams_payload(path) as payload:
        payload.setdefault("policytree", {})[policytree_cost_key(args.treatment_cost)] = {
            **best,
            "metric": "aipw_net_policy_value",
            "grid_results": results,
            "protocol": {"evaluation_mu": args.mu_model_type, "seed": args.seed, "folds": args.n_folds_dams,
                         "n_samples": len(y), "treatment_cost": args.treatment_cost},
        }
    update(work, f"选中 depth={best['depth']} · split_step={best['split_step']} · "
           f"min_node_size={best['min_node_size']}", complete=True)
    print(f"[finetune_policytree] selected {best} → {path}")


if __name__ == "__main__":
    main()
