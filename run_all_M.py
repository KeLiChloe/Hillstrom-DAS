"""
Sweep DAST segment count M and compare OPE curves to meta-learner baselines.

Pickle layout (same sidecar convention as run_sims.py):
  results[i]["dast"]["dr"]["5"]  -> policy value at M=5
  results[i]["dast"]["stz"]["5"]["t_learner"]     -> STZ_basic advantage vs baseline at M=5
  results[i]["dast"]["stz_vr"]["5"]["t_learner"]  -> STZ_VR advantage vs baseline at M=5
  results[i]["dast"]["best_M"]        -> DAMS-selected M (same rule as run_sims)
  results[i]["t_learner"]["dr"]  -> scalar baseline (no M axis)

  STZ implementation actions live in {stem}_stz.pkl sidecar next to the main pkl.
  Uses hparams_jan/{dataset}/{target}.json (finetune_mu + finetune_dast), like run_sims.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import gzip
import io
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from causal_forest import CAUSAL_FOREST_VARIANTS, fit_multiarm_causal_forest, predict_best_action_multiarm
from cohort_split import cohort_size, split_metadata
from data_utils import (
    DATASET_LOADERS,
    mu_loader_options,
    segmentation_scaler,
    prepare_pilot_impl,
    verify_impl_customer_alignment,
)
from dr_learner import (
    dr_learner_policy_binary,
    dr_learner_policy_k_armed,
    fit_dr_learner_binary,
    fit_dr_learner_k_armed,
)
from estimation import DEFAULT_LOGISTIC_ACTION_C, cost_adjusted_argmax_rows
from evaluation import (
    _build_mu_matrix,
    _get_propensity_per_action,
    compute_dr_gamma_matrix,
    evaluate_policy_dr,
    evaluate_policy_dm,
    evaluate_policy_ipw,
)
from outcome_model import LIGHTGBM_CLASSIFIER_POS_WEIGHT, mu_preprocessing, tau_model_type_from_mu
from exp_io import json_safe, write_run_params_json
from experiment_progress import simulation_progress
from mu_hparams import (
    load_logistic_action_c,
    logistic_action_key,
    resolve_experiment_hparams,
)
from s_learner import fit_s_learner, predict_mu_s_learner_matrix
from segmentation import (
    DAMS_MU_PROTOCOL, DAMS_TIE_BREAK, DEFAULT_M_CANDIDATES,
    add_dams_inner_crossfit_argument, prepare_dams_fold_scores, run_dast_all_M_curves,
)
from t_learner import fit_t_learner, predict_mu_t_learner_matrix
from x_learner import fit_x_learner, predict_best_action_x_learner

# Meta-learner baselines only (DAST is evaluated per M separately).
ALGO_LIST = [*CAUSAL_FOREST_VARIANTS, "t_learner", "s_learner", "x_learner", "dr_learner"]

eval_methods = ["dr", "ipw", "dm"]
eval_classes = {
    "dr": evaluate_policy_dr,
    "ipw": evaluate_policy_ipw,
    "dm": evaluate_policy_dm,
}

DEFAULT_EXP_ROOT = "exp_fixed_split"
TRAIN_FRAC = 0.7


def resolve_out_path(
    *,
    exp_root: str,
    dataset: str,
    target_col: str,
    mu_model_type: str,
) -> Path:
    """{exp_root}/{dataset}/{target}/{mu_model_type}/all_M/{target}.pkl"""
    out_dir = Path(exp_root) / dataset / target_col / mu_model_type / "all_M"
    return (out_dir / f"{target_col}.pkl").resolve()


def resolve_stz_pkl_path(out_path: str) -> str:
    root, ext = os.path.splitext(out_path)
    if not ext:
        ext = ".pkl"
    return root + "_stz" + ext


def _dast_impl_key(M: int) -> str:
    return f"dast_M{int(M)}"


def _impl_actions_from_segments(seg_labels_impl, action_per_segment):
    seg = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action_per_segment, dtype=int)
    return action[seg].astype(int)


def _record_impl_action(impl_actions, algo, seg_labels_impl, action_per_segment=None):
    if action_per_segment is None:
        impl_actions[algo] = np.asarray(seg_labels_impl, dtype=int).copy()
    else:
        impl_actions[algo] = _impl_actions_from_segments(
            seg_labels_impl, action_per_segment
        )


def _attach_sim_implementation(
    sim_result,
    impl_actions,
    *,
    impl_customer_id,
    D_impl,
    y_impl,
    D_cohort,
    y_cohort,
    cohort_size,
    gamma_impl=None,
    mu_impl=None,
):
    """Match run_sims.attach_sim_implementation sidecar fields."""
    verify_impl_customer_alignment(
        impl_customer_id,
        D_impl,
        y_impl,
        D_cohort,
        y_cohort,
        context="run_all_M.attach_sim_implementation",
    )
    customer_id = np.asarray(impl_customer_id, dtype=np.int32)
    D = np.asarray(D_impl, dtype=np.int8)
    y = np.asarray(y_impl, dtype=np.float32)
    n = len(customer_id)

    order = np.argsort(customer_id, kind="stable")
    customer_id = customer_id[order]
    D = D[order]
    y = y[order]

    actions = {}
    for algo, arr in impl_actions.items():
        a = np.asarray(arr, dtype=int)
        if len(a) != n:
            raise ValueError(
                f"implementation alignment error for {algo}: "
                f"len(actions)={len(a)} != n_impl={n}"
            )
        actions[algo] = a[order].astype(np.int8)

    gamma_out = None
    if gamma_impl is not None:
        gamma_arr = np.asarray(gamma_impl, dtype=np.float32)
        if gamma_arr.shape[0] != n:
            raise ValueError(
                f"implementation alignment error for Gamma: "
                f"rows={gamma_arr.shape[0]} != n_impl={n}"
            )
        gamma_out = gamma_arr[order]

    mu_out = None
    if mu_impl is not None:
        mu_arr = np.asarray(mu_impl, dtype=np.float32)
        if mu_arr.shape[0] != n:
            raise ValueError(
                f"implementation alignment error for mu_impl: "
                f"rows={mu_arr.shape[0]} != n_impl={n}"
            )
        mu_out = mu_arr[order]

    sim_result["implementation"] = {
        "customer_id": customer_id,
        "D": D,
        "y": y,
        "Gamma": gamma_out,
        "mu_impl": mu_out,
        "actions": actions,
        "cohort_size": int(cohort_size),
        "n_impl": int(n),
    }


def _main_payload_for_save(experiment_data: dict) -> dict:
    return {
        "params": experiment_data["params"],
        "results": [
            {k: v for k, v in run.items() if k != "implementation"}
            for run in experiment_data["results"]
        ],
    }


def _stz_payload_for_save(experiment_data: dict, stz_path: str) -> dict:
    params = experiment_data["params"]
    return {
        "params": {
            "sample_frac": params.get("sample_frac"),
            "data_split": params.get("data_split"),
            "cohort_size": params.get("cohort_size"),
            "seed_sequence": params.get("seed_sequence"),
            "seeds": list(params.get("seeds", [])),
            "N_sim": params.get("N_sim"),
            "dataset": params.get("dataset"),
            "target_col": params.get("target_col"),
            "mu_crossfit_folds": params.get("mu_crossfit_folds"),
            "out_path": params.get("out_path"),
            "stz_path": stz_path,
        },
        "results": [
            {"seed": run["seed"], "implementation": run["implementation"]}
            for run in experiment_data["results"]
            if "implementation" in run
        ],
    }


def _save_experiment_checkpoints(out_path: str, stz_path: str, experiment_data: dict) -> None:
    _pkl_dump(out_path, _main_payload_for_save(experiment_data))
    _pkl_dump(stz_path, _stz_payload_for_save(experiment_data, stz_path))
    write_run_params_json(out_path, experiment_data.get("params", {}))
    simulation_progress(experiment_data, "全 M 实验")


def _compute_dast_stz_scores(sim_result: dict, M_candidates: list[int]) -> None:
    analysis_dir = _REPO_ROOT / "analysis"
    if str(analysis_dir) not in sys.path:
        sys.path.insert(0, str(analysis_dir))
    from stz import STZ_VR, STZ_basic

    stz_by_M: dict[str, dict[str, float]] = {}
    stz_vr_by_M: dict[str, dict[str, float]] = {}
    for M in M_candidates:
        dast_key = _dast_impl_key(M)
        stz_by_M[str(M)] = {}
        stz_vr_by_M[str(M)] = {}
        for algo in ALGO_LIST:
            adv = STZ_basic(sim_result, dast_key, algo)
            if np.isfinite(adv):
                stz_by_M[str(M)][algo] = float(adv)
            adv_vr = STZ_VR(sim_result, dast_key, algo)
            if np.isfinite(adv_vr):
                stz_vr_by_M[str(M)][algo] = float(adv_vr)
    sim_result["dast"]["stz"] = stz_by_M
    sim_result["dast"]["stz_vr"] = stz_vr_by_M


def _pkl_dump(path: str, data) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb", compresslevel=6) as f:
        pickle.dump(data, f, protocol=4)


def _set_thread_env(n: int) -> None:
    n = int(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)
    os.environ["HILLSTORM_SKLEARN_N_JOBS"] = str(n)


def _prepare_fresh_experiment(
    out_path: str,
    expected_params: dict,
    fig_dir: Path | None,
) -> dict:
    """Start a new run, overwriting any existing checkpoint and figures."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        with gzip.open(out, "rb") as stream:
            previous = pickle.load(stream)["params"]
        if previous.get("data_split") != expected_params.get("data_split"):
            raise ValueError(f"Different data partition in {out}. Choose another --exp-root.")
        out.unlink()
        print(f"[OVERWRITE] Removed existing checkpoint: {out}")

    stz_path = Path(resolve_stz_pkl_path(out_path))
    if stz_path.is_file():
        stz_path.unlink()
        print(f"[OVERWRITE] Removed existing STZ sidecar: {stz_path}")

    if fig_dir is not None:
        fig_path = Path(fig_dir)
        if fig_path.is_dir():
            removed = 0
            for f in fig_path.glob("*.png"):
                f.unlink()
                removed += 1
            if removed:
                print(f"[OVERWRITE] Cleared {removed} figure(s) in {fig_path}")

    return {"params": dict(expected_params), "results": []}


def _evaluate_baseline(
    algo: str,
    X_pilot,
    D_pilot,
    y_pilot,
    X_impl,
    D_impl,
    y_impl,
    mu_pilot_models,
    action_K: int,
    seed: int,
    meta_learner_mu_model_type: str,
    meta_mu_hparams=None,
    treatment_cost: float = 0.0,
    mu_pilot_oof: np.ndarray | None = None,
    target=None, segment_scaler=None,
) -> dict:
    """Fit one meta-learner baseline and return OPE metrics + runtime."""
    mu_model_type = meta_learner_mu_model_type
    t0 = time.perf_counter()
    actions_all = np.arange(action_K, dtype=int)
    action_identity = actions_all.copy()

    if algo == "t_learner":
        models = fit_t_learner(
            X_pilot, D_pilot, y_pilot,
            K=action_K, model_type=mu_model_type, random_state=seed,
            mu_hparams=meta_mu_hparams, target=target,
        )
        mu_mat = predict_mu_t_learner_matrix(models, X_impl)
        seg_labels_impl = cost_adjusted_argmax_rows(
            mu_mat, treatment_cost=treatment_cost,
        )

    elif algo == "s_learner":
        model = fit_s_learner(
            X_pilot, D_pilot, y_pilot,
            K=action_K, model_type=mu_model_type, random_state=seed,
            mu_hparams=meta_mu_hparams, target=target,
        )
        mu_mat = predict_mu_s_learner_matrix(model, X_impl, K=action_K)
        seg_labels_impl = cost_adjusted_argmax_rows(
            mu_mat, treatment_cost=treatment_cost,
        )

    elif algo == "x_learner":
        x_models = fit_x_learner(
            X_pilot=X_pilot,
            D_pilot=D_pilot,
            y_pilot=y_pilot,
            mu_pilot_models=mu_pilot_models,
            control_action=0,
            mu_model_type=mu_model_type,
            random_state=seed,
            mu_hparams=meta_mu_hparams,
            mu_pilot_oof=mu_pilot_oof,
        )
        seg_labels_impl, mu_hat_x = predict_best_action_x_learner(
            x_learner_models=x_models,
            X=X_impl,
            mu_pilot_models=mu_pilot_models,
        )
        seg_labels_impl = cost_adjusted_argmax_rows(
            mu_hat_x, treatment_cost=treatment_cost,
        )

    elif algo == "dr_learner":
        pi_vec = _get_propensity_per_action(D_pilot, actions_all, propensities=None)
        if action_K > 2:
            dr_model = fit_dr_learner_k_armed(
                X=X_pilot, D=D_pilot, y=y_pilot,
                K=action_K, pi=pi_vec, baseline=0, n_folds=3,
                mu_model_type=mu_model_type,
                tau_model_type=tau_model_type_from_mu(mu_model_type),
                mu_hparams=meta_mu_hparams, target=target,
            )
            seg_labels_impl, mu_hat_dr = dr_learner_policy_k_armed(dr_model, X_impl)
        else:
            dr_model = fit_dr_learner_binary(
                X=X_pilot, D=D_pilot, y=y_pilot,
                e=float(pi_vec[1]), n_folds=3,
                mu_model_type=mu_model_type,
                tau_model_type=tau_model_type_from_mu(mu_model_type),
                mu_hparams=meta_mu_hparams, target=target,
            )
            seg_labels_impl, mu_hat_dr = dr_learner_policy_binary(dr_model, X_impl)
        seg_labels_impl = cost_adjusted_argmax_rows(
            mu_hat_dr, treatment_cost=treatment_cost,
        )

    elif algo in CAUSAL_FOREST_VARIANTS:
        cf_model = fit_multiarm_causal_forest(
            segment_scaler.transform(X_pilot) if segment_scaler else X_pilot, y_pilot, D_pilot,
            action_levels=actions_all, num_trees=CAUSAL_FOREST_VARIANTS[algo], seed=int(seed),
        )
        seg_labels_impl, mu_hat_cf = predict_best_action_multiarm(
            cf_model, segment_scaler.transform(X_impl) if segment_scaler else X_impl
        )
        seg_labels_impl = cost_adjusted_argmax_rows(
            mu_hat_cf, treatment_cost=treatment_cost,
        )

    else:
        raise ValueError(f"Unknown baseline algorithm: {algo}")

    out = {}
    for ev in eval_methods:
        value = eval_classes[ev](
            X_impl, D_impl, y_impl,
            seg_labels_impl,
            mu_pilot_models,
            action_identity,
            propensities=None,
        )
        out[ev] = float(value["value_mean"])
    if algo in CAUSAL_FOREST_VARIANTS:
        out["num_trees"] = CAUSAL_FOREST_VARIANTS[algo]
    out["time"] = float(time.perf_counter() - t0)
    return out, seg_labels_impl.astype(int)


def run_single_all_M_experiment(
    *,
    sample_frac: float,
    pilot_frac: float,
    train_frac: float,
    dataset: str,
    target_col: str,
    mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    action_method: str,
    M_candidates: list[int],
    seed: int,
    meta_learner_mu_model_type: str,
    ope_mu_hparams=None,
    meta_mu_hparams=None,
    min_leaf_size: int,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    treatment_cost: float = 0.0,
    n_folds_dams: int = 5,
    mu_crossfit_folds: int | None = None,
    dams_inner_crossfit_folds: int | None = None,
) -> dict:
    if not meta_learner_mu_model_type:
        raise ValueError("meta_learner_mu_model_type is required")
    min_leaf_size = int(min_leaf_size)
    treatment_cost = float(treatment_cost)
    n_folds_dams = int(n_folds_dams)
    if dataset not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {dataset}")

    X, y, D = DATASET_LOADERS[dataset](
        sample_frac=sample_frac, seed=seed, target_col=target_col, **mu_loader_options(dataset)
    )

    timings = {}
    prep_out = prepare_pilot_impl(
        X, y, D, pilot_frac=pilot_frac, mu_model_type=mu_model_type,
        return_impl_customer_id=True, target=target_col,
        mu_hparams=ope_mu_hparams,
        mu_crossfit_folds=mu_crossfit_folds,
        timings=timings,
    )
    mu_pilot_oof = None
    if mu_crossfit_folds is not None:
        *prep_out, mu_pilot_oof = prep_out
    (
        X_pilot,
        X_impl,
        D_pilot,
        D_impl,
        y_pilot,
        y_impl,
        mu_pilot_models,
        Gamma_pilot,
        impl_customer_id,
    ) = prep_out
    cohort_size = len(X)
    scores_started = time.perf_counter()
    gamma_impl = compute_dr_gamma_matrix(
        X_impl,
        D_impl,
        y_impl,
        mu_pilot_models,
        propensities=None,
    ).astype(np.float32)
    mu_impl = _build_mu_matrix(
        mu_pilot_models, X_impl, Gamma_pilot.shape[1]
    ).astype(np.float32)

    common_time = timings["common_time"] + (time.perf_counter() - scores_started)
    action_K = Gamma_pilot.shape[1]
    impl_actions: dict[str, np.ndarray] = {}

    sim_result: dict = {"seed": int(seed), "common_time": common_time}
    for algo in ALGO_LIST:
        sim_result[algo] = {}
    sim_result["dast"] = {}

    scaler = segmentation_scaler(dataset, X)
    for algo in ALGO_LIST:
        metrics, seg_labels_impl = _evaluate_baseline(
            algo,
            X_pilot, D_pilot, y_pilot,
            X_impl, D_impl, y_impl,
            mu_pilot_models,
            action_K,
            seed,
            meta_learner_mu_model_type=meta_learner_mu_model_type,
            meta_mu_hparams=meta_mu_hparams, target=target_col, segment_scaler=scaler,
            treatment_cost=treatment_cost,
            mu_pilot_oof=mu_pilot_oof,
        )
        sim_result[algo] = metrics
        _record_impl_action(impl_actions, algo, seg_labels_impl)

    print("\n" + "=" * 60)
    print("DAST: sweep M and evaluate on implementation set")
    print("=" * 60)
    t0 = time.perf_counter()
    dams_folds = prepare_dams_fold_scores(
        X_pilot, D_pilot, y_pilot, mu_model_type, ope_mu_hparams,
        n_folds=n_folds_dams, inner_crossfit_folds=dams_inner_crossfit_folds, target=target_col,
    )
    best_M, pilot_by_M = run_dast_all_M_curves(
        scaler.transform(X_pilot) if scaler else X_pilot, D_pilot, y_pilot,
        scaler.transform(X_impl) if scaler else X_impl,
        Gamma_pilot,
        M_candidates,
        min_leaf_size=min_leaf_size,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        action_method=action_method,
        n_folds=n_folds_dams,
        treatment_cost=treatment_cost,
        logistic_action_c=logistic_action_c,
        standardize_logistic=dataset == "lazada",
        dams_folds=dams_folds,
    )
    sim_result["dast"]["best_M"] = int(best_M)
    sim_result["dast"]["n_leaves"] = len(pilot_by_M[best_M][1])
    for ev in eval_methods:
        sim_result["dast"][ev] = {}
        for M, (seg_labels_impl, action_pilot) in pilot_by_M.items():
            value = eval_classes[ev](
                X_impl, D_impl, y_impl,
                seg_labels_impl,
                mu_pilot_models,
                action_pilot,
                propensities=None,
            )
            sim_result["dast"][ev][str(M)] = float(value["value_mean"])
            _record_impl_action(
                impl_actions, _dast_impl_key(M), seg_labels_impl, action_pilot
            )
    sim_result["dast"]["time"] = float(time.perf_counter() - t0)

    _attach_sim_implementation(
        sim_result,
        impl_actions,
        impl_customer_id=impl_customer_id,
        D_impl=D_impl,
        y_impl=y_impl,
        D_cohort=D,
        y_cohort=y,
        cohort_size=cohort_size,
        gamma_impl=gamma_impl,
        mu_impl=mu_impl,
    )
    _compute_dast_stz_scores(sim_result, M_candidates)

    print("\nResult for this run:")
    for k, v in sim_result.items():
        if k == "dast":
            summary = {"best_M": v.get("best_M"), "time": v.get("time")}
            for ev in eval_methods:
                if ev in v and isinstance(v[ev], dict):
                    summary[ev] = {m: round(val, 6) for m, val in v[ev].items()}
            print(f"{k:20s}: {summary}")
        elif isinstance(v, dict):
            print(f"{k:20s}: {v}")
        else:
            print(f"{k:20s}: {v}")

    return sim_result


def _run_worker(payload: dict) -> dict:
    inner_threads = int(payload.get("inner_threads", 1))
    _set_thread_env(inner_threads)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return run_single_all_M_experiment(
            sample_frac=payload["sample_frac"],
            pilot_frac=payload["pilot_frac"],
            train_frac=payload["train_frac"],
            dataset=payload["dataset"],
            target_col=payload["target_col"],
            mu_model_type=payload["mu_model_type"],
            meta_learner_mu_model_type=payload["meta_learner_mu_model_type"],
            value_type_dast=payload["value_type_dast"],
            value_type_dams=payload["value_type_dams"],
            action_method=payload["action_method"],
            M_candidates=payload["M_candidates"],
            seed=int(payload["seed"]),
            ope_mu_hparams=payload.get("ope_mu_hparams"),
            meta_mu_hparams=payload.get("meta_mu_hparams"),
            min_leaf_size=int(payload["min_leaf_size"]),
            logistic_action_c=payload["logistic_action_c"],
            treatment_cost=float(payload.get("treatment_cost", 0.0)),
            n_folds_dams=int(payload.get("n_folds_dams", 5)),
            mu_crossfit_folds=payload.get("mu_crossfit_folds"),
            dams_inner_crossfit_folds=payload.get("dams_inner_crossfit_folds"),
        )


def _plot_all_M_at_end(
    experiment_data: dict,
    *,
    fig_dir: Path | None,
    no_plot: bool,
) -> None:
    """After all sims finish, plot every run × eval method via analysis/plot_all_M."""
    if no_plot or fig_dir is None:
        return
    results = experiment_data.get("results") or []
    if not results:
        print("[WARN] No results to plot.")
        return
    try:
        from analysis.plot_all_M import plot_experiment
    except ImportError:
        print(
            "[WARN] analysis/plot_all_M.py not available; skipping auto-plot."
        )
        return

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    eval_methods = ("dr",)
    print(f"\n[PLOT] Writing figures under {fig_dir} "
          f"({len(results)} run(s) × {len(eval_methods)} methods)")
    for run_index in range(len(results)):
        for eval_method in eval_methods:
            try:
                plot_experiment(
                    experiment_data,
                    fig_dir=fig_dir,
                    run_index=run_index,
                    eval_method=eval_method,
                )
            except Exception as exc:
                print(
                    f"[WARN] plot failed run_index={run_index} "
                    f"eval={eval_method}: {exc}"
                )
    print("[PLOT] Done.")


def run_multiple_all_M_experiments(
    *,
    N_sim: int,
    sample_frac: float,
    pilot_frac: float,
    train_frac: float,
    out_path: str,
    dataset: str,
    target_col: str,
    mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    action_method: str,
    M_candidates: list[int],
    seed_sequence: int | None,
    n_jobs: int,
    meta_learner_mu_model_type: str,
    fig_dir: Path | None = None,
    no_plot: bool = False,
    mu_hparams_json: str | None = None,
    ope_mu_hparams=None,
    meta_mu_hparams=None,
    min_leaf_size: int,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    treatment_cost: float = 0.0,
    n_folds_dams: int = 5,
    mu_crossfit_folds: int | None = None,
    dams_inner_crossfit_folds: int | None = None,
) -> dict:
    if not meta_learner_mu_model_type:
        raise ValueError("meta_learner_mu_model_type is required")
    if mu_crossfit_folds is not None and mu_crossfit_folds < 2:
        raise ValueError("mu_crossfit_folds must be >= 2.")
    min_leaf_size = int(min_leaf_size)
    treatment_cost = float(treatment_cost)
    n_folds_dams = int(n_folds_dams)
    inner_threads = 1
    n_jobs = int(n_jobs)
    max_attempts = int(N_sim) * 5
    out_path = str(Path(out_path).expanduser().resolve())

    expected_params = {
        "data_split": split_metadata(dataset),
        "cohort_size": cohort_size(dataset, sample_frac),
        "value_type": value_type_dast,
        "experiment_type": "all_M",
        "dams_mu_protocol": DAMS_MU_PROTOCOL,
        "dams_inner_crossfit_folds": dams_inner_crossfit_folds,
        "standardize_logistic": dataset == "lazada" and action_method == "logistic",
        "action_method": action_method,
        "logistic_action_c": logistic_action_c,
        "seed_sequence": seed_sequence,
        "sample_frac": sample_frac,
        "pilot_frac": pilot_frac,
        "train_frac": train_frac,
        "N_sim": int(N_sim),
        "dataset": dataset,
        "target_col": target_col,
        "mu_model_type": mu_model_type,
        "treatment_cost": float(treatment_cost),
        "mu_hparams_json": mu_hparams_json,
        "meta_learner_mu_model_type": meta_learner_mu_model_type,
        "ope_mu_hparams": json_safe(ope_mu_hparams or {}),
        "meta_mu_hparams": json_safe(meta_mu_hparams or {}),
        "mu_preprocessing": mu_preprocessing(mu_model_type, target_col),
        "dams_tie_break": DAMS_TIE_BREAK,
        "min_leaf_size": min_leaf_size,
        "n_folds_dams": n_folds_dams,
        "mu_crossfit_folds": mu_crossfit_folds,
        "out_path": out_path,
        "n_jobs": n_jobs,
        "inner_threads": inner_threads,
        "ALGO_LIST": list(ALGO_LIST),
        "eval_methods": list(eval_methods),
        "M_candidates": list(M_candidates),
        "seeds": [],
        "attempts_used": 0,
    }

    if "lightgbm_clf" in (mu_model_type, meta_learner_mu_model_type):
        expected_params["lightgbm_clf_scale_pos_weight"] = LIGHTGBM_CLASSIFIER_POS_WEIGHT

    experiment_data = _prepare_fresh_experiment(out_path, expected_params, fig_dir)
    experiment_data["params"]["out_path"] = out_path
    stz_path = resolve_stz_pkl_path(out_path)
    experiment_data["params"]["stz_path"] = stz_path
    json_path = write_run_params_json(out_path, experiment_data["params"])
    simulation_progress(experiment_data, "全 M 实验")
    print(f"Wrote run params → {json_path}")

    print("Experiment parameters:")
    for k, v in experiment_data["params"].items():
        if k == "seeds":
            print(f"  {k:15s}: <successful seeds, filled as runs complete>")
        else:
            print(f"  {k:15s}: {v}")

    def _payload(seed: int) -> dict:
        return {
            "sample_frac": sample_frac,
            "pilot_frac": pilot_frac,
            "train_frac": train_frac,
            "dataset": dataset,
            "target_col": target_col,
            "mu_model_type": mu_model_type,
            "meta_learner_mu_model_type": meta_learner_mu_model_type,
            "value_type_dast": value_type_dast,
            "value_type_dams": value_type_dams,
            "action_method": action_method,
            "M_candidates": list(M_candidates),
            "seed": int(seed),
            "inner_threads": inner_threads,
            "ope_mu_hparams": ope_mu_hparams,
            "meta_mu_hparams": meta_mu_hparams,
            "min_leaf_size": min_leaf_size,
            "logistic_action_c": logistic_action_c,
            "treatment_cost": treatment_cost,
            "n_folds_dams": n_folds_dams,
            "mu_crossfit_folds": mu_crossfit_folds,
            "dams_inner_crossfit_folds": dams_inner_crossfit_folds,
        }

    if n_jobs <= 1:
        _set_thread_env(inner_threads)
        attempts_used = int(experiment_data["params"].get("attempts_used", 0))
        while len(experiment_data["results"]) < N_sim:
            if attempts_used >= max_attempts:
                experiment_data["params"]["attempts_used"] = attempts_used
                _save_experiment_checkpoints(out_path, stz_path, experiment_data)
                raise RuntimeError(
                    f"Exceeded max_attempts={max_attempts}; "
                    f"only {len(experiment_data['results'])}/{N_sim} successes."
                )
            attempts_used += 1
            experiment_data["params"]["attempts_used"] = attempts_used
            seed = random.randint(0, 1_000_000)
            try:
                res = run_single_all_M_experiment(
                    sample_frac=sample_frac,
                    pilot_frac=pilot_frac,
                    train_frac=train_frac,
                    dataset=dataset,
                    target_col=target_col,
                    mu_model_type=mu_model_type,
                    meta_learner_mu_model_type=meta_learner_mu_model_type,
                    value_type_dast=value_type_dast,
                    value_type_dams=value_type_dams,
                    action_method=action_method,
                    M_candidates=M_candidates,
                    seed=int(seed),
                    ope_mu_hparams=ope_mu_hparams,
                    meta_mu_hparams=meta_mu_hparams,
                    min_leaf_size=min_leaf_size,
                    logistic_action_c=logistic_action_c,
                    treatment_cost=treatment_cost,
                    n_folds_dams=n_folds_dams,
                    mu_crossfit_folds=mu_crossfit_folds,
                    dams_inner_crossfit_folds=dams_inner_crossfit_folds,
                )
                experiment_data["results"].append(res)
                experiment_data["params"]["seeds"].append(int(seed))
                _save_experiment_checkpoints(out_path, stz_path, experiment_data)
                run_index = len(experiment_data["results"]) - 1
                print(f'[SIM {run_index + 1}/{N_sim}] saved -> {out_path}')
                print("-" * 60)
            except Exception:
                import traceback
                traceback.print_exc()
                _save_experiment_checkpoints(out_path, stz_path, experiment_data)
                continue
    else:
        _set_thread_env(inner_threads)
        t_start = time.perf_counter()
        pending: dict = {}
        attempts_used = int(experiment_data["params"].get("attempts_used", 0))

        def submit_one(pool_ex):
            nonlocal attempts_used
            if attempts_used >= max_attempts:
                return False
            s = random.randint(0, 1_000_000)
            fut = pool_ex.submit(_run_worker, _payload(s))
            pending[fut] = s
            attempts_used += 1
            experiment_data["params"]["attempts_used"] = attempts_used
            return True

        with cf.ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for _ in range(min(n_jobs, N_sim - len(experiment_data["results"]))):
                if not submit_one(ex):
                    break

            while len(experiment_data["results"]) < N_sim:
                if not pending:
                    if attempts_used >= max_attempts:
                        break
                    if not submit_one(ex):
                        break
                done, _ = cf.wait(set(pending.keys()), return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    seed_used = pending.pop(fut)
                    if len(experiment_data["results"]) >= N_sim:
                        continue
                    try:
                        res = fut.result()
                    except Exception:
                        import traceback
                        traceback.print_exc()
                        _save_experiment_checkpoints(out_path, stz_path, experiment_data)
                        if len(experiment_data["results"]) < N_sim and submit_one(ex):
                            pass
                        continue
                    experiment_data["results"].append(res)
                    experiment_data["params"]["seeds"].append(int(seed_used))
                    _save_experiment_checkpoints(out_path, stz_path, experiment_data)
                    completed = len(experiment_data["results"])
                    run_index = completed - 1
                    elapsed = time.perf_counter() - t_start
                    pct = 100.0 * completed / N_sim
                    print(
                        f"\r[SIM {completed}/{N_sim}] {pct:6.2f}% | "
                        f"elapsed {elapsed:8.1f}s | saved -> {out_path}",
                        end="",
                        flush=True,
                    )
                    if completed < N_sim:
                        submit_one(ex)
        print("")

    print("\nALL SIMULATIONS DONE.")
    print(f"Results saved in '{out_path}'")
    _plot_all_M_at_end(
        experiment_data,
        fig_dir=fig_dir,
        no_plot=no_plot,
    )
    return experiment_data


def _parse_M_candidates(raw: str | None) -> list[int]:
    if raw is None:
        return list(DEFAULT_M_CANDIDATES)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --M-candidates.")
    return [int(p) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep DAST segment count M vs meta-learner baselines "
            "(hparams from finetune JSON, same as run_sims). "
            "After all sims, auto-runs analysis/plot_all_M.py (disable with --no-plot)."
        )
    )
    parser.add_argument(
        "--exp-root",
        "--exp_root",
        default=os.environ.get("EXP_ROOT", DEFAULT_EXP_ROOT),
        help=f"Experiment root directory (default: {DEFAULT_EXP_ROOT}, or $EXP_ROOT)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=DATASET_LOADERS,
        required=True,
    )
    parser.add_argument("--target", type=str, required=True, help="Target column")
    parser.add_argument("--sample_frac", type=float, required=True, help="Fraction of the experiment partition")
    parser.add_argument(
        "--pilot_frac",
        type=float,
        default=0.40,
        help="Fraction of cohort used as pilot (default: 0.40)",
    )
    parser.add_argument(
        "--mu_model_type",
        "--mu-head",
        type=str,
        required=True,
        choices=[
            "linear",
            "mlp_reg",
            "lightgbm_reg",
            "logistic",
            "mlp_clf",
            "lightgbm_clf",
            "xgboost_reg",
            "xgboost_clf",
        ],
        help="Shared outcome model for DR scores, policy evaluation, and meta-learners.",
    )
    parser.add_argument(
        "--value_type", "--value-type", choices=("auto", "hybrid", "dr"), default="auto",
        help="Shared value estimator for DAST splitting and DAMS selection.",
    )
    parser.add_argument(
        "--action_method",
        type=str,
        choices=["diff_in_means", "gamma", "logistic"],
        required=True,
        help="Method to estimate segment-level action",
    )
    parser.add_argument(
        "--M-candidates",
        "--M_candidates",
        dest="M_candidates",
        default=None,
        help=f"Comma-separated M values (default: {DEFAULT_M_CANDIDATES})",
    )
    parser.add_argument(
        "--N-sim",
        "--N_sim",
        type=int,
        default=1,
        dest="N_sim",
        help="Number of simulation runs (default: 1)",
    )
    parser.add_argument(
        "--seed_sequence",
        type=int,
        default=None,
        help="Seed for random.seed() before drawing run seeds",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Parallel simulation workers (default: 1)",
    )
    parser.add_argument(
        "--n_folds_dams",
        type=int,
        default=5,
        help="K-fold DAMS folds for DAST M-selection (default: 5)",
    )
    parser.add_argument(
        "--mu-crossfit-folds", "--mu_crossfit_folds", type=int,
        help="Cross-fit pilot outcome models with K folds (K >= 2; disabled by default)",
    )
    parser.add_argument(
        "--fig-dir",
        "--fig_dir",
        default=None,
        help="Figure output directory (default: <pkl_parent>/figures)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip auto-plot via analysis/plot_all_M.py at the end",
    )
    parser.add_argument(
        "--treatment_cost",
        type=float,
        default=0.0,
        help="Per-unit implementation cost c for action selection and DAST/DAMS (default: 0)",
    )
    parser.add_argument(
        "--mu_hparams_json",
        type=str,
        default=None,
        help="Optional JSON path within hparams_jan. Defaults to hparams_jan/{dataset}/{target}.json.",
    )
    add_dams_inner_crossfit_argument(parser)
    args = parser.parse_args()

    if args.treatment_cost < 0:
        parser.error("--treatment_cost must be >= 0")
    if args.n_folds_dams < 1:
        parser.error("--n_folds_dams must be >= 1")
    if args.mu_crossfit_folds is not None and args.mu_crossfit_folds < 2:
        parser.error("--mu-crossfit-folds must be >= 2")

    if args.seed_sequence is not None:
        random.seed(args.seed_sequence)
        print(f"Using fixed sequence seed: {args.seed_sequence}")

    M_candidates = _parse_M_candidates(args.M_candidates)

    # Keep tuned hyperparameters fixed across the cost sweep.
    hparams_cost = 0.0
    mu_hparams_path, ope_mu_hparams, meta_mu_hparams, min_leaf_size, args.value_type = resolve_experiment_hparams(
        dataset=args.dataset,
        target=args.target,
        mu_model_type=args.mu_model_type,
        value_type=args.value_type,
        explicit_path=args.mu_hparams_json,
        require_leaf=True,
        treatment_cost=hparams_cost,
    )
    print(f"  value_type: {args.value_type}")
    print(f"Loaded permanent hparams from {mu_hparams_path}")
    print(f"  shared outcome model ({args.mu_model_type}): {ope_mu_hparams}")
    print(f"  min_leaf_size: {min_leaf_size}")
    logistic_action_c = DEFAULT_LOGISTIC_ACTION_C
    if args.action_method == "logistic":
        key = logistic_action_key(args.mu_model_type, args.value_type, args.value_type,
                                  hparams_cost, min_leaf_size, args.n_folds_dams, M_candidates)
        logistic_action_c = load_logistic_action_c(mu_hparams_path, key)
        print(f"  DAST Logistic action C: {logistic_action_c:g}")

    out_path = resolve_out_path(
        exp_root=args.exp_root,
        dataset=args.dataset,
        target_col=args.target,
        mu_model_type=args.mu_model_type,
    )
    if args.mu_crossfit_folds is not None:
        out_path = out_path.parent.with_name(f"all_M_mu_crossfit_{args.mu_crossfit_folds}") / out_path.name
    if args.dams_inner_crossfit_folds is not None:
        out_path = out_path.parent.with_name(f"{out_path.parent.name}_dams_inner_cf_{args.dams_inner_crossfit_folds}") / out_path.name
    print(f"Output path: {out_path}")
    fig_dir = (
        Path(args.fig_dir).expanduser().resolve()
        if args.fig_dir
        else (out_path.parent / "figures")
    )
    no_plot = bool(args.no_plot)

    run_multiple_all_M_experiments(
        N_sim=args.N_sim,
        sample_frac=args.sample_frac,
        pilot_frac=args.pilot_frac,
        train_frac=TRAIN_FRAC,
        out_path=str(out_path),
        dataset=args.dataset,
        target_col=args.target,
        mu_model_type=args.mu_model_type,
        meta_learner_mu_model_type=args.mu_model_type,
        value_type_dast=args.value_type,
        value_type_dams=args.value_type,
        action_method=args.action_method,
        M_candidates=M_candidates,
        seed_sequence=args.seed_sequence,
        n_jobs=args.n_jobs,
        fig_dir=fig_dir,
        no_plot=no_plot,
        mu_hparams_json=mu_hparams_path,
        ope_mu_hparams=ope_mu_hparams,
        meta_mu_hparams=meta_mu_hparams,
        min_leaf_size=min_leaf_size,
        logistic_action_c=logistic_action_c,
        treatment_cost=args.treatment_cost,
        n_folds_dams=args.n_folds_dams,
        mu_crossfit_folds=args.mu_crossfit_folds,
        dams_inner_crossfit_folds=args.dams_inner_crossfit_folds,
    )


if __name__ == "__main__":
    main()
