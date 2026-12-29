#!/usr/bin/env python3
"""Tune DAS value type and leaf size, or Logistic action C, by held-out AIPW value."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from experiment_progress import report
from tuning_parallel import add_jobs_argument, run_folds
from cohort_split import validate_tuning_partition
from data_utils import DATASET_LOADERS
from evaluation import compute_dr_gamma_matrix
from estimation import DEFAULT_LOGISTIC_ACTION_C
from mu_hparams import (
    DEFAULT_LEAF_GRID,
    default_mu_hparams_path,
    selection_key,
    load_hparams_payload,
    logistic_action_key,
    selected_value_type,
    edit_hparams_payload,
    upsert_dast_entry,
    _params_for_type,
    _has_type,
    _require_dast_leaf,
)
from outcome_model import fit_mu_models
from segmentation import DAMS_TIE_BREAK, DEFAULT_M_CANDIDATES, run_dast_dams

DEFAULT_SEED = 42
DEFAULT_N_FOLDS_DAMS = 5


def _parse_int_list(raw: str | None, default: list[int] | tuple[int, ...]) -> list[int]:
    if not raw:
        return list(default)
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty list: {raw!r}")
    return vals


def _policy_splits(X, D, y, args):
    levels, arm_counts = np.unique(D, return_counts=True)
    if len(levels) < 2 or not 2 <= args.n_folds_dams <= arm_counts.min():
        raise ValueError("Policy CV requires at least two folds and each arm in every fold.")
    if not np.array_equal(levels, np.arange(len(levels))):
        raise ValueError("Policy CV requires consecutive action IDs starting at 0.")

    strata = D
    if np.isin(y, [0, 1]).all():
        joint = 2 * D + y.astype(int)
        if np.unique(joint, return_counts=True)[1].min() >= args.n_folds_dams:
            strata = joint
    splitter = StratifiedKFold(n_splits=args.n_folds_dams, shuffle=True, random_state=args.seed)
    return enumerate(splitter.split(X, strata), start=1)


def _fit_policy_mu(X, D, y, train, validation, model_type, params, seed):
    models = fit_mu_models(
        X[train], D[train], y[train], mu_model_type=model_type,
        random_state=seed, mu_hparams=params,
    )
    gamma = compute_dr_gamma_matrix(
        X[validation], D[validation], y[validation], models, propensities=None,
    )
    return models, gamma


def policy_folds(X, D, y, args, mu_params):
    """Fit the outcome models exclusively on each outer training fold."""
    for fold, (train, validation) in _policy_splits(X, D, y, args):
        models, gamma = _fit_policy_mu(
            X, D, y, train, validation, args.mu_model_type, mu_params, args.seed + fold,
        )
        yield fold, train, validation, models, gamma


def policy_values(gamma, action, cost):
    action = np.asarray(action, dtype=int)
    values = gamma[np.arange(len(gamma)), action] - cost * (action != 0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite AIPW policy value.")
    return values


def _dast_fold(fold, data, X, D, y, args, M_candidates, value_type, L, c, *, progress):
    train, val, gamma_train, gamma_val = data
    if progress is not None:
        progress(fold - 1, f"第 {fold}/{args.n_folds_dams} 折")
    # Inner DAMS selects M without seeing the outer validation fold.
    tree, _, M, actions = run_dast_dams(
        X[train], D[train], y[train], gamma_train,
        M_candidates=M_candidates, min_leaf_size=L,
        value_type_dast=value_type, value_type_dams=value_type,
        action_method=args.action_method, n_folds=args.n_folds_dams,
        cv_random_state=args.seed + fold, treatment_cost=args.treatment_cost,
        logistic_action_c=c,
        standardize_logistic=args.dataset == "lazada",
    )
    action = np.asarray(actions)[tree.assign(X[val])]
    return float(policy_values(gamma_val, action, args.treatment_cost).sum()), int(M)


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--mu_model_type", required=True, help="Outcome model used to build AIPW scores")
    parser.add_argument("--value_type", "--value-type", choices=("auto", "hybrid", "dr"), default="auto")
    parser.add_argument(
        "--action_method",
        choices=["diff_in_means", "gamma", "logistic"],
        default="diff_in_means",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n_folds_dams", type=int, default=DEFAULT_N_FOLDS_DAMS)
    parser.add_argument(
        "--M_candidates",
        type=str,
        default=None,
        help=f"Comma-separated M grid (default: {DEFAULT_M_CANDIDATES})",
    )
    parser.add_argument(
        "--leaf_grid",
        type=str,
        default=None,
        help=f"Comma-separated min_leaf_size grid (default: {list(DEFAULT_LEAF_GRID)})",
    )
    parser.add_argument(
        "--treatment_cost",
        type=float,
        default=0.0,
        help="Per-unit implementation cost c for action selection and DAST/DAMS (default: 0)",
    )
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--logistic-action-only", action="store_true",
                        help="Tune C using the existing DAST value type and leaf size")
    parser.add_argument("--logistic-c-grid", default="0.01,0.1,1",
                        help="Comma-separated C grid for --logistic-action-only")
    add_jobs_argument(parser)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    if args.n_folds_dams < 2:
        parser.error("--n_folds_dams must be at least 2")
    if args.treatment_cost < 0:
        parser.error("--treatment_cost must be >= 0")
    if args.logistic_action_only:
        try:
            c_grid = sorted({float(c) for c in args.logistic_c_grid.split(",")})
        except ValueError:
            parser.error("--logistic-c-grid must contain comma-separated positive numbers")
        if any(not np.isfinite(c) or c <= 0 for c in c_grid):
            parser.error("--logistic-c-grid must contain finite positive numbers")
        if args.leaf_grid:
            parser.error("--logistic-action-only uses the tuned leaf size and cannot take --leaf_grid")
        args.action_method = "logistic"
    else:
        c_grid = [DEFAULT_LOGISTIC_ACTION_C]

    out_path = Path(
        args.out_json
        if args.out_json
        else default_mu_hparams_path(args.dataset, args.target)
    )
    existing = load_hparams_payload(out_path)
    if existing is None:
        raise SystemExit(
            f"[finetune_dast] missing μ hparams file: {out_path.resolve()}\n"
            f"  Run finetune_mu.py first for {args.dataset}/{args.target}."
        )
    validate_tuning_partition(existing, args.dataset, args.target)
    if not _has_type(existing, args.mu_model_type):
        raise SystemExit(f"Missing μ hyperparameters for {args.mu_model_type} in {out_path}")
    if args.dataset == "lazada" and not args.logistic_action_only:
        key = selection_key(args.mu_model_type, args.treatment_cost)
        saved = existing.get("dast_selection", {}).get(key, {})
        if saved.get("status") == "complete" and args.value_type == "auto":
            print(f"[finetune_dast] {key} already complete in {out_path}")
            return
    ope_params = _params_for_type(existing, args.mu_model_type)
    work_units = 0

    def update(done, detail, complete=False):
        report("DAST 调参", out_path, args.dataset, args.target, args.mu_model_type,
               done, work_units, detail, complete=complete)

    update(0, "加载调参集")
    loader = DATASET_LOADERS[args.dataset]
    X, y, D = loader(
        sample_frac=1.0, seed=args.seed, target_col=args.target, tuning=True
    )
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)
    D = np.asarray(D).astype(int)
    value_types = ("hybrid", "dr") if args.value_type == "auto" else (args.value_type,)
    M_candidates = _parse_int_list(args.M_candidates, DEFAULT_M_CANDIDATES)
    leaf_grid = _parse_int_list(args.leaf_grid, list(DEFAULT_LEAF_GRID))
    if args.logistic_action_only:
        if not np.isin(y, [0, 1]).all():
            parser.error("--logistic-action-only requires a binary outcome")
        value_type = args.value_type
        if value_type == "auto":
            value_type = selected_value_type(
                args.dataset, args.target, args.mu_model_type, args.treatment_cost, out_path
            )
        value_types = (value_type,)
        leaf_grid = [_require_dast_leaf(
            existing, out_path, dataset=args.dataset, target=args.target,
            value_type_dast=value_type, value_type_dams=value_type,
            mu_model_type=args.mu_model_type, treatment_cost=args.treatment_cost,
        )]
    if min(leaf_grid) < 1 or min(M_candidates) < 1:
        parser.error("Leaf sizes and segment counts must be positive")
    print(
        f"[finetune_dast] n={len(y)} "
        f"mu={args.mu_model_type} leaf_grid={leaf_grid} value_types={value_types}"
    )

    # Reuse the same held-out observations and nuisance predictions across the grid.
    grid = list(product(value_types, leaf_grid, c_grid))
    work_units = len(grid) * args.n_folds_dams
    update(0, "准备交叉验证折")
    folds = []
    for fold, train, val, models, gamma_val in policy_folds(X, D, y, args, ope_params):
        gamma_train = compute_dr_gamma_matrix(X[train], D[train], y[train], models)
        folds.append((fold, (train, val, gamma_train, gamma_val)))

    results = []
    protocol = {
        "dataset": args.dataset,
        "n_samples": len(y),
        "action_method": args.action_method,
        "standardize_logistic": args.dataset == "lazada" and args.action_method == "logistic",
        "outer_folds": args.n_folds_dams,
        "target": args.target,
        "n_folds_dams": int(args.n_folds_dams),
        "dams_tie_break": DAMS_TIE_BREAK,
        "M_candidates": list(M_candidates),
        "leaf_grid": list(leaf_grid),
        "value_types": list(value_types),
        "mu_model_type": args.mu_model_type,
        "treatment_cost": float(args.treatment_cost),
        "seed": int(args.seed),
    }

    def ranking(row):
        return (-row["cv_score"], row["min_leaf_size"], value_types.index(row["value_type"]),
                row.get("C", DEFAULT_LOGISTIC_ACTION_C))

    def checkpoint(status):
        with edit_hparams_payload(out_path) as payload:
            store = payload.get("dast")
            for value_type in value_types:
                rows = [r for r in results if r["value_type"] == value_type]
                if not rows:
                    continue
                entry = {
                    **min(rows, key=ranking),
                    "metric": "aipw_net_policy_value", "grid_results": rows, "status": status,
                    "protocol": dict(protocol, value_type_dast=value_type, value_type_dams=value_type),
                }
                store = upsert_dast_entry(
                    store, entry, mu_model_type=args.mu_model_type,
                    value_type_dast=value_type, value_type_dams=value_type,
                    treatment_cost=args.treatment_cost,
                )
            payload["dast"] = store
            key = selection_key(args.mu_model_type, args.treatment_cost)
            payload.setdefault("dast_selection", {})[key] = {
                **min(results, key=ranking), "status": status, "metric": "aipw_net_policy_value",
            }

    for value_type, L, c in tqdm(grid, desc="DAST grid"):
        detail = f"{value_type}, min_leaf_size={L}"
        if args.logistic_action_only:
            detail += f", Logistic action C={c:g}"
        tqdm.write(detail)
        def fold_progress(done, message):
            update(len(results) * args.n_folds_dams + done,
                   f"候选 {len(results)+1}/{len(grid)} · {detail} · {message}")

        scores = run_folds(
            _dast_fold, folds, X, D, y, args, M_candidates, value_type, L, c,
            jobs=args.jobs, progress=fold_progress,
        )
        total = 0.0
        fold_segments = []
        for value, segments in scores:
            total += value
            fold_segments.append(segments)
        score = total / len(y)
        results.append({"value_type": value_type, "min_leaf_size": L,
                        "fold_M": fold_segments, "cv_score": score})
        if args.logistic_action_only:
            results[-1]["C"] = c
        else:
            checkpoint("in_progress")

    best = min(results, key=ranking)
    if args.logistic_action_only:
        key = logistic_action_key(args.mu_model_type, best["value_type"], best["value_type"],
                                  args.treatment_cost, best["min_leaf_size"], args.n_folds_dams,
                                  M_candidates)
        with edit_hparams_payload(out_path) as payload:
            payload.setdefault("logistic_action", {})[key] = {
                **best, "metric": "aipw_net_policy_value", "grid_results": results, "protocol": protocol,
            }
        update(work_units, f"选中 Logistic action C={best['C']:g}", True)
        print(f"[finetune_dast] selected Logistic action C={best['C']:g} "
              f"AIPW={best['cv_score']:.7g} → {out_path}")
        return
    checkpoint("complete")
    update(work_units, f"选中 {best['value_type']} · 叶子下限 {best['min_leaf_size']}", True)
    print(f"[finetune_dast] selected value_type={best['value_type']} "
          f"min_leaf_size={best['min_leaf_size']} AIPW={best['cv_score']:.7g} → {out_path}")


if __name__ == "__main__":
    main()
