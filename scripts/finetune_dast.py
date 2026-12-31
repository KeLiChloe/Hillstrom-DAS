#!/usr/bin/env python3
"""Tune DAS value type and leaf size, or Logistic action C, by held-out AIPW value."""
from __future__ import annotations

import argparse
import sys
from uuid import uuid4
from argparse import Namespace
from itertools import product
from pathlib import Path

if not __package__:
    # Support direct execution via python scripts/finetune_*.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from joblib import Parallel, delayed, parallel_config

from experiment_progress import report, report_fold
from cohort_split import validate_tuning_partition
from data_utils import DATASET_LOADERS, mu_loader_options
from evaluation import compute_dr_gamma_matrix
from estimation import DEFAULT_LOGISTIC_ACTION_C
from mu_hparams import (
    DEFAULT_DAST_LEAF_GRID,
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
from outcome_model import fit_mu_models, mu_preprocessing
from segmentation import (
    DAMS_MU_PROTOCOL, DAMS_TIE_BREAK, DEFAULT_M_CANDIDATES,
    add_dams_inner_crossfit_argument, prepare_dams_fold_scores, run_dast_dams,
)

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


def _fit_policy_mu(X, D, y, train, validation, model_type, params, seed, *, target=None):
    models = fit_mu_models(
        X[train], D[train], y[train], mu_model_type=model_type,
        random_state=seed, mu_hparams=params, target=target,
    )
    gamma = compute_dr_gamma_matrix(
        X[validation], D[validation], y[validation], models, propensities=None,
    )
    return models, gamma


def policy_values(gamma, action, cost):
    action = np.asarray(action, dtype=int)
    values = gamma[np.arange(len(gamma)), action] - cost * (action != 0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite AIPW policy value.")
    return values


class _TrackedFolds:
    """Expose the same prepared splits and report when DAMS starts each one."""
    def __init__(self, folds, update):
        self.folds = folds
        self.update = update

    def __len__(self):
        return len(self.folds)

    def __iter__(self):
        for inner, split in enumerate(self.folds, 1):
            self.update("dams", inner)
            yield split
        self.update("refit", len(self.folds))


def _dast_fold(fold, data, X, D, y, args, M_candidates, value_type, L, c, *, progress):
    train, val, gamma_train, gamma_val, dams_folds = data
    dams_folds = _TrackedFolds(dams_folds, progress)
    # Inner DAMS selects M without seeing the outer validation fold.
    tree, _, M, actions = run_dast_dams(
        X[train], D[train], y[train], gamma_train,
        M_candidates=M_candidates, min_leaf_size=L,
        value_type_dast=value_type, value_type_dams=value_type,
        action_method=args.action_method, n_folds=args.n_folds_dams,
        treatment_cost=args.treatment_cost,
        logistic_action_c=c,
        standardize_logistic=True,
        standardize_variance=True,
        dams_folds=dams_folds,
    )
    action = np.asarray(actions)[tree.assign(X[val])]
    return float(policy_values(gamma_val, action, args.treatment_cost).sum()), int(M)


def _score_grid_fold(X, D, y, args, mu_params, M_candidates, grid, fold, split):
    """Fit nuisance models once, then evaluate the whole grid on this outer fold."""
    def update(phase, inner=0):
        report_fold(args.monitor_key, args.fold_run, fold, len(scores), candidate, phase, inner)

    scores = []
    candidate = ""
    update("prepare")
    train, val = split
    models, gamma_val = _fit_policy_mu(
        X, D, y, train, val, args.mu_model_type, mu_params, args.seed + fold, target=args.target,
    )
    gamma_train = compute_dr_gamma_matrix(X[train], D[train], y[train], models)
    dams_folds = prepare_dams_fold_scores(
        X[train], D[train], y[train], args.mu_model_type, mu_params,
        n_folds=args.n_folds_dams, cv_random_state=args.seed + fold,
        inner_crossfit_folds=args.dams_inner_crossfit_folds, target=args.target,
    )
    data = (train, val, gamma_train, gamma_val, dams_folds)
    for value_type, L, c in grid:
        candidate = f"C={c:g}" if args.logistic_action_only else f"{value_type} · 叶子下限 {L}"
        scores.append(_dast_fold(fold, data, X, D, y, args, M_candidates, value_type, L, c,
                                 progress=update))
        update("complete" if len(scores) == len(grid) else "scored")
    return args.mu_model_type, fold, scores


def _tuning_stage(args):
    return "Logistic action 调参" if args.logistic_action_only else "DAST 调参"


def _save_grid_results(args, out_path, n_samples, M_candidates, grid, fold_scores):
    value_types = list(dict.fromkeys(value_type for value_type, _, _ in grid))
    leaf_grid = list(dict.fromkeys(leaf for _, leaf, _ in grid))
    work_units = len(grid) * args.n_folds_dams
    results = []
    for index, (value_type, leaf, c) in enumerate(grid):
        scores = [fold_scores[fold][index] for fold in sorted(fold_scores)]
        total = sum(value for value, _ in scores)
        row = dict(value_type=value_type, min_leaf_size=leaf,
                   fold_M=[segments for _, segments in scores], cv_score=total / n_samples)
        if args.logistic_action_only:
            row["C"] = c
        results.append(row)

    def update(done, detail, complete=False):
        report(_tuning_stage(args), out_path, args.dataset, args.target, args.mu_model_type,
               done, work_units, detail, complete=complete,
               fold_run=args.fold_run, fold_count=args.n_folds_dams)

    protocol = {
        "dataset": args.dataset,
        "n_samples": n_samples,
        "action_method": args.action_method,
        "training_only_scaling": True,
        "standardize_logistic": args.action_method == "logistic",
        "outer_folds": args.n_folds_dams,
        "target": args.target,
        "n_folds_dams": int(args.n_folds_dams),
        "dams_tie_break": DAMS_TIE_BREAK,
        "mu_preprocessing": mu_preprocessing(args.mu_model_type, args.target),
        "dams_mu_protocol": DAMS_MU_PROTOCOL,
        "dams_inner_crossfit_folds": args.dams_inner_crossfit_folds,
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

    def checkpoint():
        with edit_hparams_payload(out_path) as payload:
            store = payload.get("dast")
            for value_type in value_types:
                rows = [r for r in results if r["value_type"] == value_type]
                if not rows:
                    continue
                entry = {
                    **min(rows, key=ranking),
                    "metric": "aipw_net_policy_value", "grid_results": rows, "status": "complete",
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
                **min(results, key=ranking), "status": "complete", "metric": "aipw_net_policy_value",
                "mu_preprocessing": protocol["mu_preprocessing"],
                "training_only_scaling": True,
                "dams_mu_protocol": DAMS_MU_PROTOCOL,
                "dams_inner_crossfit_folds": args.dams_inner_crossfit_folds,
            }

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
    checkpoint()
    update(work_units, f"选中 {best['value_type']} · 叶子下限 {best['min_leaf_size']}", True)
    print(f"[finetune_dast] selected value_type={best['value_type']} "
          f"min_leaf_size={best['min_leaf_size']} AIPW={best['cv_score']:.7g} → {out_path}")


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--mu_model_type", "--mu_model_types", nargs="+", required=True,
                        help="Outcome models used to build AIPW scores")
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
        help=f"Comma-separated min_leaf_size grid (default: {list(DEFAULT_DAST_LEAF_GRID)})",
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
    parser.add_argument("--logistic-c-grid", default="0.001,0.01,0.1,1",
                        help="Comma-separated C grid for --logistic-action-only")
    add_dams_inner_crossfit_argument(parser)
    parser.add_argument("--jobs", type=int, default=1,
                        help="Maximum concurrent model/outer-fold tasks")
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
            f"  Run python scripts/finetune_mu.py first for {args.dataset}/{args.target}."
        )
    validate_tuning_partition(existing, args.dataset, args.target)
    model_types = list(dict.fromkeys(args.mu_model_type))
    M_candidates = _parse_int_list(args.M_candidates, DEFAULT_M_CANDIDATES)
    default_leaves = _parse_int_list(args.leaf_grid, list(DEFAULT_DAST_LEAF_GRID))
    if min(default_leaves) < 1 or min(M_candidates) < 1:
        parser.error("Leaf sizes and segment counts must be positive")

    configs = {}
    for model in model_types:
        if not _has_type(existing, model):
            raise SystemExit(f"Missing μ hyperparameters for {model} in {out_path}")
        settings = Namespace(**vars(args))
        settings.mu_model_type = model
        if args.dataset == "lazada" and not args.logistic_action_only:
            key = selection_key(model, args.treatment_cost)
            saved = existing.get("dast_selection", {}).get(key, {})
            if (saved.get("status") == "complete" and args.value_type == "auto"
                    and saved.get("training_only_scaling")
                    and saved.get("mu_preprocessing") == mu_preprocessing(model, args.target)
                    and saved.get("dams_mu_protocol") == DAMS_MU_PROTOCOL
                    and saved.get("dams_inner_crossfit_folds") == args.dams_inner_crossfit_folds):
                print(f"[finetune_dast] {key} already complete in {out_path}")
                continue
        value_types = ("hybrid", "dr") if args.value_type == "auto" else (args.value_type,)
        leaf_grid = default_leaves
        if args.logistic_action_only:
            value_type = args.value_type
            if value_type == "auto":
                value_type = selected_value_type(
                    args.dataset, args.target, model, args.treatment_cost, out_path,
                )
            value_types = (value_type,)
            leaf_grid = [_require_dast_leaf(
                existing, out_path, dataset=args.dataset, target=args.target,
                value_type_dast=value_type, value_type_dams=value_type,
                mu_model_type=model, treatment_cost=args.treatment_cost,
            )]
        grid = list(product(value_types, leaf_grid, c_grid))
        configs[model] = (settings, _params_for_type(existing, model), grid)
        settings.fold_run = uuid4().hex
        settings.monitor_key = report(
            _tuning_stage(args), out_path, args.dataset, args.target, model,
            0, len(grid) * args.n_folds_dams, "等待外层折", fold_run=settings.fold_run,
            fold_count=args.n_folds_dams,
        )
    if not configs:
        return

    X, y, D = DATASET_LOADERS[args.dataset](
        sample_frac=1.0, seed=args.seed, target_col=args.target, tuning=True,
        **mu_loader_options(args.dataset),
    )
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)
    D = np.asarray(D, dtype=int)
    if args.logistic_action_only and not np.isin(y, [0, 1]).all():
        parser.error("--logistic-action-only requires a binary outcome")
    splits = list(_policy_splits(X, D, y, args))

    tasks = [
        (settings, params, grid, fold, split)
        for settings, params, grid in configs.values()
        for fold, split in splits
    ]
    workers = min(args.jobs, len(tasks))
    print(f"[finetune_dast] n={len(y)} · {len(configs)} models · up to {workers} model/fold tasks")
    completed = {model: {} for model in configs}

    def candidates():
        if workers == 1:
            for settings, params, grid, fold, split in tasks:
                yield _score_grid_fold(
                    X, D, y, settings, params, M_candidates, grid, fold, split,
                )
            return
        with parallel_config(backend="loky", inner_max_num_threads=1):
            yield from Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
                delayed(_score_grid_fold)(
                    X, D, y, settings, params, M_candidates, grid, fold, split,
                )
                for settings, params, grid, fold, split in tasks
            )

    for model, fold, scores in candidates():
        settings, _, grid = configs[model]
        completed[model][fold] = scores
        done = len(completed[model])
        if done == len(splits):
            _save_grid_results(settings, out_path, len(y), M_candidates, grid, completed[model])
        else:
            report(_tuning_stage(args), out_path, args.dataset, args.target, model,
                   done * len(grid), len(grid) * len(splits),
                   f"已完成 {done}/{len(splits)} 个外层折",
                   fold_run=settings.fold_run, fold_count=len(splits))


if __name__ == "__main__":
    main()
