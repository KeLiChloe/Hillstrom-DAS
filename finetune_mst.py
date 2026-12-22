#!/usr/bin/env python3
"""Tune MST depth limits and per-action leaf sizes by held-out AIPW policy value."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from cohort_split import validate_tuning_partition
from data_utils import DATASET_LOADERS
from estimation import estimate_segment_policy
from evaluation import compute_dr_gamma_matrix
from experiment_progress import report
from finetune_dast import policy_folds, policy_values
from finetune_policytree import positive_int_grid
from mu_hparams import (
    DEFAULT_LEAF_GRID, _has_type, _params_for_type, default_mu_hparams_path,
    load_hparams_payload, mst_config_key, edit_hparams_payload,
)
from segmentation import fit_mst_fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--mu_model_type", required=True)
    parser.add_argument("--depth-grid", type=positive_int_grid, default="1,2,3")
    parser.add_argument("--leaf-grid", type=positive_int_grid, default=DEFAULT_LEAF_GRID,
                        help="Minimum samples per action in a leaf. Defaults to 5,10,20,50.")
    parser.add_argument("--action_method", choices=("diff_in_means", "gamma", "logistic"),
                        default="diff_in_means")
    parser.add_argument("--treatment_cost", type=float, default=0.0)
    parser.add_argument("--folds", dest="n_folds_dams", type=int, default=5,
                        help="Number of outer validation folds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path)
    args = parser.parse_args()
    if args.n_folds_dams < 2:
        parser.error("--folds must be at least 2")
    if not np.isfinite(args.treatment_cost) or args.treatment_cost < 0:
        parser.error("--treatment_cost must be finite and nonnegative")

    path = args.out_json or default_mu_hparams_path(args.dataset, args.target)
    payload = load_hparams_payload(path)
    if payload is None or not _has_type(payload, args.mu_model_type):
        parser.error(f"Missing μ parameters for {args.mu_model_type} in {path}. Run finetune_mu.py first.")
    validate_tuning_partition(payload, args.dataset, args.target)
    mu_params = _params_for_type(payload, args.mu_model_type)
    grid = list(product(args.depth_grid, args.leaf_grid))
    work = len(grid) * args.n_folds_dams

    def update(done, detail, complete=False):
        report("MST 调参", path, args.dataset, args.target, args.mu_model_type,
               done, work, detail, complete=complete)

    update(0, "加载调参集")
    X, y, D = DATASET_LOADERS[args.dataset](
        sample_frac=1.0, seed=args.seed, target_col=args.target, tuning=True,
    )
    X, y, D = np.asarray(X), np.asarray(y, dtype=float), np.asarray(D, dtype=int)
    totals = np.zeros(len(grid))
    for fold, train, val, models, gamma_val in policy_folds(X, D, y, args, mu_params):
        X_tr, y_tr, D_tr = X[train], y[train], D[train]
        gamma_train = compute_dr_gamma_matrix(X_tr, D_tr, y_tr, models)
        for i, (depth, leaf) in enumerate(grid):
            update((fold - 1) * len(grid) + i,
                   f"第 {fold}/{args.n_folds_dams} 折 · depth={depth} · 叶子下限 {leaf}")
            tree, labels = fit_mst_fixed(
                X_tr, D_tr, y_tr, min_leaf_size=leaf, max_depth=depth,
            )
            actions = estimate_segment_policy(
                X_tr, y_tr, D_tr, labels, method=args.action_method,
                Gamma=gamma_train, treatment_cost=args.treatment_cost,
            )
            totals[i] += policy_values(gamma_val, np.asarray(actions)[tree.assign(X[val])],
                                      args.treatment_cost).sum()

    results = [{"max_depth": depth, "min_leaf_size": leaf, "cv_score": float(total / len(y))}
               for (depth, leaf), total in zip(grid, totals)]
    best = min(results, key=lambda row: (-row["cv_score"], row["max_depth"], -row["min_leaf_size"]))
    key = mst_config_key(args.mu_model_type, args.action_method, args.treatment_cost)
    with edit_hparams_payload(path) as payload:
        payload.setdefault("mst", {})[key] = {
            **best, "metric": "aipw_net_policy_value", "grid_results": results,
            "protocol": {"seed": args.seed, "outer_folds": args.n_folds_dams,
                         "n_samples": len(y)},
        }
    update(work, f"选中 depth={best['max_depth']} · 叶子下限 {best['min_leaf_size']}", complete=True)
    print(f"[finetune_mst] selected {best} → {path}")


if __name__ == "__main__":
    main()
