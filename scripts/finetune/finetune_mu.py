#!/usr/bin/env python3
"""
One-shot μ hyperparameter finetune (standalone; not part of experiment sweeps).

For each (dataset, target), tune ALL μ model types on the tuning partition and write
one permanent JSON under hparams_jan/{dataset}/{target}.json. run_sims.py later
picks the entry matching --mu_model_type for both DR scores and meta-learners.
"""

from __future__ import annotations

import argparse
import sys
import itertools
import os
from pathlib import Path

if not __package__:
    # Support direct execution via python scripts/finetune/finetune_*.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from experiment_progress import report
from cohort_split import split_metadata, validate_tuning_partition
from data_utils import DATASET_LOADERS, mu_loader_options
from mu_hparams import ALL_MU_MODEL_TYPES, default_mu_hparams_path, load_hparams_payload, edit_hparams_payload
from outcome_model import LIGHTGBM_CLASSIFIER_POS_WEIGHT, is_classifier_mu_type, make_mu_model, predict_mu_values, mu_preprocessing

N_FOLDS = 5
DEFAULT_SEED = 42


def _param_grid(mu_model_type: str, *, dataset=None, target=None) -> list[dict]:
    """Keep the original grid and add compact candidates for rare conversions."""
    if mu_model_type in ("lightgbm_reg", "lightgbm_clf"):
        keys = ("n_estimators", "learning_rate", "num_leaves", "min_child_samples")
        values = [
            [100, 300],
            [0.03, 0.05],
            [8, 15, 31],
            [20, 50],
        ]
        candidates = list(itertools.product(*values))
        candidates.extend(itertools.product([50, 100], [0.03], [4, 8], [50, 100]))
        return [dict(zip(keys, combo)) for combo in dict.fromkeys(candidates)]

    if mu_model_type in ("xgboost_reg", "xgboost_clf"):
        keys = ("n_estimators", "learning_rate", "max_depth", "min_child_weight")
        values = [[100, 300], [0.03, 0.05], [2, 3, 5], [1, 5]]
        candidates = list(itertools.product(*values))
        if mu_model_type == "xgboost_reg":
            candidates.extend(itertools.product([50, 100], [0.03], [1, 2], [5, 10]))
        else:
            candidates.extend(itertools.product([100, 300], [0.05], [1, 2], [5, 10]))
        return [dict(zip(keys, combo)) for combo in dict.fromkeys(candidates)]

    if mu_model_type in ("mlp_reg", "mlp_clf"):
        keys = ("hidden_layer_sizes", "alpha")
        values = [
            [(16,), (32,), (64,), (64, 32)],
            [1e-4, 1e-3, 1e-2, 1e-1],
        ]
        if (dataset, target) in {("criteo", "conversion"), ("hillstrom", "conversion"),
                                 ("lazada", "response")}:
            # Rare events make validation accuracy insensitive to calibration
            # and can leave the internal R² holdout with no conversions.
            # Persist the setting in params so downstream fits use it too.
            values[0].extend([(8,), (16, 8)])
            values[1].extend([1.0, 10.0])
            return [dict(zip(keys, combo), early_stopping=False)
                    for combo in itertools.product(*values)]
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    if mu_model_type == "logistic":
        return [{"C": c} for c in (0.001, 0.01, 0.1, 1.0, 10.0)]

    # linear / unknown: keep factory defaults
    return [{}]


def _fold_score(y_true, y_pred, *, classifier: bool) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if classifier:
        y_pred = np.clip(y_pred, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, y_pred, labels=[0.0, 1.0]))
    return float(mean_squared_error(y_true, y_pred))


def cv_score_for_params(
    X: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    mu_model_type: str,
    params: dict,
    *,
    n_folds: int,
    seed: int,
    target=None,
) -> float:
    """
    Weighted average of within-action K-fold CV loss (lower is better).
    Weight = number of samples in that action.
    """
    X = np.asarray(X)
    D = np.asarray(D).astype(int)
    y = np.asarray(y, dtype=float)
    classifier = is_classifier_mu_type(mu_model_type)
    actions = np.unique(D)

    total_w = 0.0
    total_loss = 0.0

    for a in actions:
        mask = D == a
        Xa, ya = X[mask], y[mask]
        n_a = int(len(ya))
        # KFold requires n_samples >= n_splits.
        if n_a < n_folds:
            continue
        if classifier and len(np.unique(ya)) < 2:
            continue

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed + int(a))
        fold_losses = []
        for fold_i, (tr, te) in enumerate(kf.split(Xa)):
            if classifier and (len(np.unique(ya[tr])) < 2 or len(np.unique(ya[te])) < 2):
                continue
            fold_params = dict(params)
            model = make_mu_model(
                mu_model_type,
                random_state=seed + 1000 * int(a) + fold_i,
                y=ya[tr],
                params=fold_params, target=target,
            )
            try:
                model.fit(Xa[tr], ya[tr])
            except ValueError:
                # MLP early_stopping's internal stratified val split can fail on
                # rare-event folds; retry once without it, else skip fold.
                if mu_model_type not in ("mlp_reg", "mlp_clf"):
                    continue
                if fold_params.get("early_stopping") is False:
                    raise
                fold_params = {**fold_params, "early_stopping": False}
                model = make_mu_model(
                    mu_model_type,
                    random_state=seed + 1000 * int(a) + fold_i,
                    y=ya[tr],
                    params=fold_params, target=target,
                )
                try:
                    model.fit(Xa[tr], ya[tr])
                except ValueError:
                    continue
            pred = predict_mu_values(model, Xa[te])
            fold_losses.append(_fold_score(ya[te], pred, classifier=classifier))

        if not fold_losses:
            continue
        total_loss += float(np.mean(fold_losses)) * n_a
        total_w += n_a

    if total_w <= 0:
        return float("inf")
    return total_loss / total_w


def _score_candidate(X, D, y, model_type, index, params, *, n_folds, seed, target):
    score = cv_score_for_params(
        X, D, y, model_type, params, n_folds=n_folds, seed=seed, target=target,
    )
    return model_type, index, score


def _best_candidate(model_type, grid, scores):
    # Iterate in grid order so ties resolve the same way regardless of worker completion order.
    best_params = {}
    best_score = float("inf")
    for params, score in zip(grid, scores):
        if score < best_score:
            best_params = params
            best_score = score
    return {
        "mu_model_type": model_type,
        "params": {
            k: list(v) if isinstance(v, tuple) else v for k, v in best_params.items()
        },
        "cv_score": None if not np.isfinite(best_score) else float(best_score),
        "metric": "log_loss" if is_classifier_mu_type(model_type) else "mse",
    }


def load_tuning_cohort(
    *,
    dataset: str,
    target: str,
    seed: int,
):
    """Load fixed tuning partition; no pilot/impl split."""
    if dataset not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {dataset}")
    X, y, D = DATASET_LOADERS[dataset](
        sample_frac=1.0, seed=seed, target_col=target, tuning=True, **mu_loader_options(dataset)
    )
    return (
        np.asarray(X),
        np.asarray(D).astype(int),
        np.asarray(y, dtype=float),
    )


def _y_is_binary(y: np.ndarray) -> bool:
    u = set(np.unique(y).tolist())
    return u.issubset({0.0, 1.0, 0, 1})


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Tune ALL μ model types once per dataset/target; "
            "save permanently under hparams_jan/{dataset}/{target}.json."
        )
    )
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS))
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--out_json",
        type=str,
        default=None,
        help="Override output path (default: hparams_jan/{dataset}/{target}.json)",
    )
    parser.add_argument(
        "--mu_model_types", nargs="+", choices=ALL_MU_MODEL_TYPES, default=None,
        help="Tune only the selected types; preserve other saved model entries (default: all).",
    )
    parser.add_argument("--n_folds", type=int, default=N_FOLDS)
    parser.add_argument("--jobs", type=int, default=os.environ.get("JOBS", "1"),
                        help="Concurrent model/parameter combinations (defaults to JOBS or 1)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    out_path = Path(
        args.out_json
        if args.out_json
        else default_mu_hparams_path(args.dataset, args.target)
    )
    existing = load_hparams_payload(out_path) or {}
    if existing:
        validate_tuning_partition(existing, args.dataset, args.target)
    models = {}  # Only models completed in this invocation count toward progress.
    types_to_tune = list(dict.fromkeys(args.mu_model_types or ALL_MU_MODEL_TYPES))
    label = ", ".join(args.mu_model_types or []) or "全部模型"
    def update(done, total, detail, complete=False):
        report("μ 调参", out_path, args.dataset, args.target, label, done, total, detail,
               complete=complete)

    update(0, 0, "加载调参集")
    X, D, y = load_tuning_cohort(
        dataset=args.dataset,
        target=args.target,
        seed=args.seed,
    )
    binary_y = _y_is_binary(y)
    if not binary_y:
        # Classifiers require {0,1} labels (e.g. spend is continuous).
        types_to_tune = [t for t in types_to_tune if not is_classifier_mu_type(t)]
        print(
            f"[finetune] y is not binary → skipping classifier types; "
            f"tuning {types_to_tune}"
        )

    print(
        f"[finetune] n={len(y)} "
        f"seed={args.seed} types={types_to_tune}"
    )

    # Incremental save: keep prior models/dast; overwrite one type at a time.
    protocol = {
        "dataset": args.dataset,
        "target": args.target,
        "tuning_on": "full_tuning_partition",
        "n_folds": int(args.n_folds),
        "seed": int(args.seed),
        "n_samples": len(y),
        "types_planned": types_to_tune,
        "types_completed": [],
    }

    grids = {mtype: _param_grid(mtype, dataset=args.dataset, target=args.target)
             for mtype in types_to_tune}
    scores = {mtype: [None] * len(grid) for mtype, grid in grids.items()}
    model_done = dict.fromkeys(grids, 0)
    seeds = {mtype: args.seed + 17 * ALL_MU_MODEL_TYPES.index(mtype) for mtype in grids}
    total = sum(map(len, grids.values()))
    workers = min(args.jobs, total)
    completed = 0
    saved_models = 0

    def update_model(mtype, done, count, detail, *, complete=False):
        if label != mtype:
            report("μ 调参", out_path, args.dataset, args.target, mtype, done, count,
                   detail, complete=complete)

    def evaluate_candidates():
        # Interleave models in the queue, while allowing multiple candidates from one model.
        tasks = (
            (mtype, index, grid[index])
            for index in range(max(map(len, grids.values()), default=0))
            for mtype, grid in grids.items() if index < len(grid)
        )
        if workers <= 1:
            for mtype, index, params in tasks:
                yield _score_candidate(
                    X, D, y, mtype, index, params, n_folds=args.n_folds,
                    seed=seeds[mtype], target=args.target,
                )
            return

        print(f"[finetune] up to {workers} concurrent model/parameter combinations")
        update(0, total, f"{workers} 个并行进程 · {len(grids)} 个模型")
        with parallel_config(backend="loky", inner_max_num_threads=1):
            yield from Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
                delayed(_score_candidate)(
                    X, D, y, mtype, index, params, n_folds=args.n_folds,
                    seed=seeds[mtype], target=args.target,
                )
                for mtype, index, params in tasks
            )

    for mtype, index, score in evaluate_candidates():
        scores[mtype][index] = score
        model_done[mtype] += 1
        completed += 1
        count = len(grids[mtype])
        if model_done[mtype] < count:
            update_model(mtype, model_done[mtype], count, f"已评估 {model_done[mtype]}/{count} 组")
            update(completed, total, f"{mtype} · 已评估 {model_done[mtype]}/{count} 组")
        tqdm.write(f"  {mtype} [{index + 1}/{count}] score={score:.6g} params={grids[mtype][index]}")
        if model_done[mtype] < count:
            continue

        result = _best_candidate(mtype, grids[mtype], scores[mtype])
        if mtype in ("mlp_reg", "mlp_clf") and result["cv_score"] is None:
            raise RuntimeError(f"No valid CV score for {mtype}. Existing parameters were not replaced.")
        models[mtype] = result
        models[mtype]["mu_preprocessing"] = mu_preprocessing(mtype, args.target)
        if mtype == "lightgbm_clf":
            models[mtype]["scale_pos_weight"] = LIGHTGBM_CLASSIFIER_POS_WEIGHT
        protocol["types_completed"] = [
            t for t in types_to_tune if t in models
        ]
        protocol["types_tuned"] = list(protocol["types_completed"])
        with edit_hparams_payload(out_path) as payload:
            if payload:
                validate_tuning_partition(payload, args.dataset, args.target)
            payload.setdefault("data_split", split_metadata(args.dataset))
            payload["target"] = args.target
            payload.setdefault("models", {})[mtype] = models[mtype]
            payload["protocol"] = dict(protocol)
        saved = out_path.resolve()
        saved_models += 1
        update_model(mtype, count, count, "参数已保存", complete=True)
        update(completed, total, f"已保存 {saved_models}/{len(grids)} 个模型", completed == total)
        block = models[mtype]
        tqdm.write(
            f"[finetune] checkpoint → {saved} "
            f"({mtype}: {block.get('metric')}={block.get('cv_score')})"
        )

    print("\n[finetune] CV summary (lower is better):")
    for mtype in types_to_tune:
        block = models.get(mtype) or {}
        print(
            f"  {mtype:16s}  {block.get('metric', '?'):8s}  "
            f"{block.get('cv_score')}"
        )
    print(f"\n[finetune] finished all types → {out_path.resolve()}")


if __name__ == "__main__":
    main()
