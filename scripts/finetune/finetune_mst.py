#!/usr/bin/env python3
"""Tune MST depth limits and per-action leaf sizes by held-out binary log loss."""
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

from cohort_split import split_metadata, validate_tuning_partition
from data_utils import DATASET_LOADERS, mu_loader_options
from experiment_progress import report
from tuning_parallel import add_jobs_argument, run_folds
from scripts.finetune.finetune_dast import _policy_splits
from scripts.finetune.finetune_policytree import positive_int_grid
from mst import MSTree
from mu_hparams import (
    DEFAULT_LEAF_GRID, MST_TUNING_METRIC, default_mu_hparams_path,
    load_hparams_payload, edit_hparams_payload, mst_tuning_key,
)
from segmentation import _mst_candidate_thresholds


def _mst_fold(fold, split, X, D, y, args, *, progress):
    train, val = split
    max_depth = max(args.depth_grid)
    scores = {}
    done = (fold - 1) * len(args.depth_grid) * len(args.leaf_grid)
    X_tr, y_tr, D_tr = X[train], y[train], D[train]
    X_val, y_val, D_val = X[val], y[val], D[val]
    thresholds = _mst_candidate_thresholds(X_tr)
    split_loss_cache = {}
    split_loss = getattr(args, "split_loss", "logistic")
    for leaf in args.leaf_grid:
        if progress is not None:
            progress(done, f"第 {fold}/{args.n_folds_dams} 折 · 建树到 depth={max_depth} · 叶子下限 {leaf}")
        full_tree = MSTree(X_tr, y_tr, D_tr, thresholds, min_leaf_size=leaf, max_depth=max_depth,
                           standardize_logistic=True, split_loss=split_loss)
        full_tree.build(split_loss_cache=split_loss_cache)
        for depth in args.depth_grid:
            tree = full_tree.at_depth(depth)
            scores[depth, leaf] = tree.validation_log_loss_sum(X_val, D_val, y_val)
            done += 1
    return scores


# Candidate fits within each fold share one native compute thread.
@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--split-loss", choices=("logistic", "arm_bernoulli"),
                        help="Default: arm_bernoulli for Lazada, logistic for other datasets.")
    parser.add_argument("--depth-grid", type=positive_int_grid, default="1,2,3")
    parser.add_argument("--leaf-grid", type=positive_int_grid, default=DEFAULT_LEAF_GRID,
                        help="Minimum samples per action in a leaf. Defaults to 5,10,20,50.")
    parser.add_argument("--folds", dest="n_folds_dams", type=int, default=5,
                        help="Number of outer validation folds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path)
    add_jobs_argument(parser)
    args = parser.parse_args()
    args.split_loss = args.split_loss or ("arm_bernoulli" if args.dataset == "lazada" else "logistic")
    tuning_key = mst_tuning_key(args.split_loss)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.n_folds_dams < 2:
        parser.error("--folds must be at least 2")

    path = args.out_json or default_mu_hparams_path(args.dataset, args.target)
    payload = load_hparams_payload(path)
    if payload is not None:
        validate_tuning_partition(payload, args.dataset, args.target)
    grid = list(product(args.depth_grid, args.leaf_grid))
    work = len(grid) * args.n_folds_dams

    def update(done, detail, complete=False):
        report("MST 调参", path, args.dataset, args.target, tuning_key,
               done, work, detail, complete=complete)

    update(0, "加载调参集")
    X, y, D = DATASET_LOADERS[args.dataset](
        sample_frac=1.0, seed=args.seed, target_col=args.target, tuning=True,
        **mu_loader_options(args.dataset),
    )
    X, y, D = np.asarray(X), np.asarray(y, dtype=float), np.asarray(D, dtype=int)
    if not np.isin(y, [0, 1]).all():
        parser.error("MST log loss requires a binary outcome.")
    totals = dict.fromkeys(grid, 0.0)
    scores = run_folds(
        _mst_fold, _policy_splits(X, D, y, args), X, D, y, args, jobs=args.jobs,
        progress=update, units_per_fold=len(grid),
    )
    for fold_scores in scores:
        for key in grid:
            totals[key] += fold_scores[key]

    results = [{"max_depth": depth, "min_leaf_size": leaf, "cv_score": totals[depth, leaf] / len(y)}
               for depth, leaf in grid]
    best = min(results, key=lambda row: (row["cv_score"], row["max_depth"], -row["min_leaf_size"]))
    with edit_hparams_payload(path) as payload:
        if payload:
            validate_tuning_partition(payload, args.dataset, args.target)
        else:
            payload.update(target=args.target, data_split=split_metadata(args.dataset))
        payload.setdefault("mst", {})[tuning_key] = {
            **best, "metric": MST_TUNING_METRIC, "grid_results": results,
            "protocol": {"seed": args.seed, "outer_folds": args.n_folds_dams,
                         "split_loss": args.split_loss, "n_samples": len(y), "standardize_logistic": True, "training_only_scaling": True},
        }
    update(work, f"选中 depth={best['max_depth']} · 叶子下限 {best['min_leaf_size']}", complete=True)
    print(f"[finetune_mst] selected {best} → {path}")


if __name__ == "__main__":
    main()
