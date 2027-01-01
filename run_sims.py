"""
多次重复（ Hillstrom）实验，并保存每次各算法（包括 CLR）的 value_mean 到 pkl。

Pickle layout (two files when save_offline_data=True):

  MAIN  out_path e.g. pilot_frac_005.pkl  (git-friendly, OPE only)
      data["params"]
      data["results"][i]["seed"], ["dast"], ["t_learner"], ...

  STZ   *_stz.pkl sidecar  (local only, for STZ / offline evaluators)
      data["results"][i]["seed"], ["implementation"]
          ["customer_id"], ["D"], ["y"], ["Gamma"], ["mu_impl"], ["actions"][algo]

⚠ 现在是 K-action 版本：
  - D 可以是 {0,1,...,K-1}，例如 Hillstrom 三个 action。
  - prepare_pilot_impl 返回 mu_pilot_models: dict[action] -> outcome model
  - Gamma_pilot shape = (N_pilot, K)
  - evaluator 使用多 action 版 evaluate_policy_dr
"""

import numpy as np
import pickle
import gzip
import os
import time
import random
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import traceback
import uuid
from multiprocessing import get_context
from shared_fits import FitBusy, cached, cost_sweep, fit_lock_busy, shared_fits, take_adjustment

from exp_io import json_safe, write_run_params_json
from experiment_progress import simulation_progress
from das_variants import DAS_ACTIONS, das_methods
from outcome_model import LIGHTGBM_CLASSIFIER_POS_WEIGHT, mu_preprocessing, tau_model_type_from_mu
from mu_hparams import (
    load_logistic_action_c,
    load_mst_config,
    load_policytree_config,
    logistic_action_key,
    resolve_experiment_hparams,
)


# ---------------------------------------------------------------------------
# gzip-transparent pickle helpers
# ---------------------------------------------------------------------------
def _pkl_dump(path: str | Path, data, *, compresslevel=6) -> None:
    """Write data as gzip-compressed pickle (protocol 4)."""
    temporary = Path(f"{path}.{os.getpid()}.tmp")
    try:
        with gzip.open(temporary, "wb", compresslevel=compresslevel) as f:
            pickle.dump(data, f, protocol=4)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _pkl_load(path: str):
    """Load a pickle file regardless of whether it is gzip-compressed or not."""
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, gzip.BadGzipFile):
        with open(path, "rb") as f:
            return pickle.load(f)


def _set_thread_env(n: int = 1):
    """Cap BLAS / OpenMP / sklearn threads for a single-process run."""
    n = int(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)
    os.environ["HILLSTORM_SKLEARN_N_JOBS"] = str(n)


from cohort_split import cohort_size, split_metadata
from data_utils import (
    HILLSTROM_ACTION_ORDER,
    DATASET_LOADERS,
    mu_loader_options,
    segmentation_scaler,
    prepare_pilot_impl,
    verify_impl_customer_alignment,
)

from estimation import (
    DEFAULT_LOGISTIC_ACTION_C, estimate_segment_policy, cost_adjusted_argmax_rows,
)
from evaluation import (  # 已改成多 action 版
    evaluate_policy_dr,
    evaluate_policy_dm,
    evaluate_policy_ipw,
    compute_dr_gamma_matrix,
    _build_mu_matrix,
    _get_propensity_per_action,
)
from t_learner import fit_t_learner, predict_mu_t_learner_matrix
from s_learner import fit_s_learner, predict_mu_s_learner_matrix
from dr_learner import ( dr_learner_policy_binary, fit_dr_learner_binary,
                           dr_learner_policy_k_armed,  fit_dr_learner_k_armed)
from x_learner import fit_x_learner, predict_best_action_x_learner
from causal_forest import (
            CAUSAL_FOREST_VARIANTS,
            fit_multiarm_causal_forest,
            predict_best_action_multiarm,
        )


from clr import DEFAULT_CLR_TRIES, DEFAULT_CLR_WARM_START
from segmentation import (
    DAMS_MU_PROTOCOL,
    add_dams_inner_crossfit_argument,
    prepare_dams_fold_scores,
    DAMS_TIE_BREAK,
    DEFAULT_M_CANDIDATES,
    run_kmeans_segmentation,
    run_kmeans_dams_segmentation,
    run_gmm_segmentation,
    run_gmm_dams_segmentation,
    run_dast_dams,
    run_clr_segmentation,
    run_clr_dams_segmentation,
    fit_mst_fixed,
    run_mst_dams,
)
from policytree import DEFAULT_POLICYTREE_CONFIG, run_policytree_individual

DEFAULT_MST_ACTION_METHOD = "logistic"

ALGO_LIST = ["dast", *CAUSAL_FOREST_VARIANTS, "mst-dams", "mst", "clr", "kmeans", "gmm", "t_learner", "s_learner", "x_learner", "dr_learner", "uniform"]
# ALGO_LIST = ["kmeans", "kmeans_dams", "gmm", "gmm_dams", "clr", "clr_dams", "dast"]

eval_methods = ["dr", "ipw", "dm"]

eval_classes = {
    "dr":      evaluate_policy_dr,
    "ipw":     evaluate_policy_ipw,
    "dm":      evaluate_policy_dm,
}

M_candidates = DEFAULT_M_CANDIDATES

UNIFORM_BENCHMARKS = {
    "hillstrom": {"uniform_no_email": 0, "uniform_mens_email": 1, "uniform_womens_email": 2},
    "criteo": {"uniform_control": 0, "uniform_treatment": 1},
    "lazada": {"uniform_control": 0, "uniform_treatment": 1},
}


def _requires_leaf():
    return "mst-dams" in ALGO_LIST or "dast" in ALGO_LIST or any(a in DAS_ACTIONS for a in ALGO_LIST)



def _uses_dams(algorithms):
    return bool(das_methods(algorithms, "diff_in_means") or
                {"mst-dams", "kmeans_dams", "gmm_dams", "clr_dams"}.intersection(algorithms))


META_LEARNERS = {"t_learner", "s_learner", "x_learner", "dr_learner"}
DAMS_ALGORITHM_PAIRS = (
    ("kmeans", "kmeans_dams"),
    ("gmm", "gmm_dams"),
    ("clr", "clr_dams"),
)
CLUSTER_ALGORITHMS = {name for pair in DAMS_ALGORITHM_PAIRS for name in pair}
DAMS_CLI_ALIASES = {
    "kmeans-dams": "kmeans_dams",
    "gmm-dams": "gmm_dams",
    "clr-dams": "clr_dams",
}


def _algorithm_groups(algorithms):
    shared_groups = (META_LEARNERS | {"uniform"}, CAUSAL_FOREST_VARIANTS.keys())
    groups = []
    for group in shared_groups:
        selected = [algo for algo in algorithms if algo in group]
        if selected:
            groups.append(selected)
    for algo in algorithms:
        if any(algo in group for group in groups):
            continue
        family = next((pair for pair in DAMS_ALGORITHM_PAIRS if algo in pair), (algo,))
        groups.append([name for name in algorithms if name in family])
    return groups


def _algorithms_for_dataset(dataset, algorithms=None):
    benchmarks = UNIFORM_BENCHMARKS[dataset]
    return list(dict.fromkeys(
        name for algo in (ALGO_LIST if algorithms is None else algorithms)
        for name in (benchmarks if algo == "uniform" else (algo,))
    ))


def _treatment_action_order_for_dataset(dataset: str) -> list | None:
    """Canonical integer↔label order used by the current data loaders."""
    if dataset == "hillstrom":
        return list(HILLSTROM_ACTION_ORDER)
    return None


def _impl_actions_from_segments(seg_labels_impl, action_per_segment):
    """Map per-user segment ids to recommended actions (same as evaluation.py)."""
    seg = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action_per_segment, dtype=int)
    return action[seg].astype(int)


def _record_impl_action(impl_actions, algo, seg_labels_impl, action_per_segment=None):
    """Store per-implementation-customer assigned action for offline analysis."""
    if action_per_segment is None:
        impl_actions[algo] = np.asarray(seg_labels_impl, dtype=int).copy()
    else:
        impl_actions[algo] = _impl_actions_from_segments(
            seg_labels_impl, action_per_segment
        )


def _finish_policy_timer(metrics, started):
    """Stop after policy assignment. Keep the scope on each resumable result."""
    metrics["time"] = time.perf_counter() - started + take_adjustment()
    metrics["time_scope"] = "policy_excluding_ope"


def _add_mu_timing(result, timings, *, action_method, mst_action_method, crossfit):
    """Report each policy's runtime if common inputs were prepared for it alone."""
    # Old checkpoints may lack the component times.
    if not timings or "pilot_mu_fit_time" not in timings:
        return
    result["mu_timing"] = timings
    pilot_fit = timings["pilot_mu_fit_time"]
    pilot_crossfit = timings["pilot_mu_crossfit_time"]
    pilot_scores = timings["pilot_dr_score_time"] + (pilot_crossfit if crossfit else pilot_fit)
    dams = timings.get("dams_prepare_time", 0.0)
    mst_dams = timings.get("mst_dams_prepare_time", dams)

    for name, metrics in result.items():
        if not isinstance(metrics, dict) or "time" not in metrics:
            continue
        extra = 0.0
        if name == "dast" or name in DAS_ACTIONS:
            extra = pilot_scores + dams
        elif name == "x_learner":
            extra = pilot_fit + pilot_crossfit
        elif name in CLUSTER_ALGORITHMS or name in {"mst", "mst-dams"}:
            if name == "mst-dams":
                extra = mst_dams
            elif name.endswith("_dams"):
                extra = dams
            method = mst_action_method if name == "mst" else action_method
            if method == "gamma":
                extra += pilot_scores
        metrics["time_with_mu"] = metrics["time"] + extra


def _finish_cluster_dams_timer(metrics, started, full_fits, model):
    """Include just the selected pilot fit if the baseline already performed it."""
    _finish_policy_timer(metrics, started)
    if full_fits is not None and full_fits.get(metrics["best_M"]) is model:
        metrics["time"] += model.pilot_fit_seconds


def _record_ope_scores(
    sim_result,
    algo: str,
    *,
    X_impl,
    D_impl,
    y_impl,
    seg_labels_impl,
    action_per_segment,
    mu_models,
    ope_mu_matrix=None,
):
    """Store gross OPE scalars (dm, ipw, dr)."""
    action = np.asarray(action_per_segment, dtype=int)
    for eval in eval_methods:
        kwargs = {"mu_matrix": ope_mu_matrix} if ope_mu_matrix is not None and eval in ("dr", "dm") else {}
        value = eval_classes[eval](
            X_impl,
            D_impl,
            y_impl,
            seg_labels_impl,
            mu_models,
            action,
            propensities=None, **kwargs,
        )
        sim_result[algo][eval] = float(value["value_mean"])


def normalize_main_pkl_path(out_path: str) -> str:
    """Ensure main checkpoint uses the base name (no *_stz suffix)."""
    root, ext = os.path.splitext(out_path)
    if not ext:
        ext = ".pkl"
        out_path = out_path + ext
        root, ext = os.path.splitext(out_path)
    if root.endswith("_stz"):
        root = root[: -len("_stz")]
    return root + ext


def resolve_stz_pkl_path(out_path: str) -> str:
    """Sidecar path for STZ / implementation payloads."""
    main_path = normalize_main_pkl_path(out_path)
    root, ext = os.path.splitext(main_path)
    return root + "_stz" + ext


def _main_payload_for_save(experiment_data: dict) -> dict:
    """OPE-only payload for the main checkpoint (no implementation blocks)."""
    return {
        "params": experiment_data["params"],
        "results": [
            {k: v for k, v in run.items() if k != "implementation"}
            for run in experiment_data["results"]
        ],
    }


def _stz_payload_for_save(experiment_data: dict, stz_path: str) -> dict:
    """Minimal sidecar payload for STZ evaluator offline analysis."""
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


def _merge_stz_into_results(experiment_data: dict, stz_data: dict) -> None:
    """Re-attach implementation blocks from a STZ sidecar when resuming."""
    if not isinstance(stz_data, dict):
        return
    if stz_data.get("params", {}).get("data_split") != experiment_data["params"].get("data_split"):
        raise ValueError("STZ sidecar and experiment use different data partitions.")
    impl_by_seed = {
        run["seed"]: run["implementation"]
        for run in stz_data.get("results", [])
        if isinstance(run, dict) and "implementation" in run
    }
    for run in experiment_data.get("results", []):
        seed = run.get("seed")
        if seed in impl_by_seed and "implementation" not in run:
            run["implementation"] = impl_by_seed[seed]


def _save_experiment_checkpoints(
    out_path: str,
    stz_path: str | None,
    experiment_data: dict,
    *,
    save_offline_data: bool,
) -> None:
    """Persist main OPE checkpoint and optional STZ sidecar."""
    if save_offline_data and stz_path:
        _pkl_dump(stz_path, _stz_payload_for_save(experiment_data, stz_path))
        _pkl_dump(out_path, _main_payload_for_save(experiment_data))
    else:
        _pkl_dump(out_path, experiment_data)
    write_run_params_json(out_path, experiment_data.get("params", {}))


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
    """
  Attach implementation-phase data to one simulation dict (one entry in
  experiment_data["results"]).

    Arrays are sorted by customer_id ascending. Row k refers to customer_id[k]
    (cohort row index before pilot/implementation split).
    """
    verify_impl_customer_alignment(
        impl_customer_id,
        D_impl,
        y_impl,
        D_cohort,
        y_cohort,
        context="attach_sim_implementation",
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

    verify_impl_customer_alignment(
        customer_id,
        D,
        y,
        D_cohort,
        y_cohort,
        context="attach_sim_implementation(sorted)",
    )

    # Guard: stored actions must reproduce that algo's IPW OPE on the same (D, y).
    # Catches treatment-label encoding bugs before they poison *_stz.pkl.
    from action_encoding import actions_match_ipw, ipw_value

    for algo, a in actions.items():
        block = sim_result.get(algo)
        if not isinstance(block, dict) or "ipw" not in block:
            continue
        target = float(block["ipw"])
        if not actions_match_ipw(D, y, a, target):
            got = ipw_value(D, y, a)
            raise RuntimeError(
                f"implementation action/IPW mismatch for {algo}: "
                f"IPW(D,y,actions)={got:.10g} vs stored OPE ipw={target:.10g}. "
                f"Likely a treatment-label encoding bug."
            )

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


def _prepare_scores(X, y, D, pilot_frac, mu_model_type, target_col, ope_mu_hparams,
                    save_offline_data, mu_crossfit_folds, n_folds_dams,
                    dams_inner_crossfit_folds, mst_n_folds_dams):
    # --------------------------------------------------
    # 1–3. pilot + outcome models + Gamma_pilot (K-action DR)
    # --------------------------------------------------

    timings = {}
    prep_out = prepare_pilot_impl(
        X,
        y,
        D,
        pilot_frac=pilot_frac,
        mu_model_type=mu_model_type,
        return_impl_customer_id=save_offline_data,
        mu_hparams=ope_mu_hparams,
        mu_crossfit_folds=mu_crossfit_folds, target=target_col,
        timings=timings,
    )
    mu_pilot_oof = None
    if mu_crossfit_folds is not None:
        *prep_out, mu_pilot_oof = prep_out
    if save_offline_data:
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
        gamma_impl = compute_dr_gamma_matrix(
            X_impl,
            D_impl,
            y_impl,
            mu_pilot_models,
            propensities=None,
        ).astype(np.float32)
        mu_impl = _build_mu_matrix(mu_pilot_models, X_impl, Gamma_pilot.shape[1])
    else:
        (
            X_pilot,
            X_impl,
            D_pilot,
            D_impl,
            y_pilot,
            y_impl,
            mu_pilot_models,
            Gamma_pilot,
        ) = prep_out
        impl_customer_id = None
        gamma_impl = None
        mu_impl = None

    dams_folds = mst_dams_folds = None
    if _uses_dams(ALGO_LIST):
        started = time.perf_counter()
        dams_folds = prepare_dams_fold_scores(
            X_pilot, D_pilot, y_pilot, mu_model_type, ope_mu_hparams,
            n_folds=n_folds_dams, inner_crossfit_folds=dams_inner_crossfit_folds, target=target_col,
        )
        timings["dams_prepare_time"] = time.perf_counter() - started
        timings["common_time"] += timings["dams_prepare_time"]
        mst_dams_folds = dams_folds
        if ("mst-dams" in ALGO_LIST and mst_n_folds_dams is not None
                and mst_n_folds_dams != n_folds_dams):
            started = time.perf_counter()
            mst_dams_folds = prepare_dams_fold_scores(
                X_pilot, D_pilot, y_pilot, mu_model_type, ope_mu_hparams,
                n_folds=mst_n_folds_dams, inner_crossfit_folds=dams_inner_crossfit_folds, target=target_col,
            )
            timings["mst_dams_prepare_time"] = time.perf_counter() - started
            timings["common_time"] += timings["mst_dams_prepare_time"]

    return (X_pilot, X_impl, D_pilot, D_impl, y_pilot, y_impl, mu_pilot_models,
            Gamma_pilot, impl_customer_id, mu_pilot_oof, gamma_impl, mu_impl,
            dams_folds, mst_dams_folds, timings)


def _prepare_simulation(
    sample_frac,
    pilot_frac,
    train_frac,
    dataset,
    target_col,
    mu_model_type,
    value_type_dast,
    value_type_dams,
    seed,
    action_method,
    save_offline_data=True,
    n_folds_dams=5,
    ope_mu_hparams=None,
    *,
    min_leaf_size: int | None,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    policytree_config: dict | None = None,
    mst_config: dict | None = None,
    mst_action_method: str = DEFAULT_MST_ACTION_METHOD,
    mst_split_loss: str = "logistic",
    mu_crossfit_folds: int | None = None,
    dams_inner_crossfit_folds: int | None = None,
    mst_n_folds_dams: int | None = None,
    treatment_cost: float = 0.0,
    criteo_source: str = "sklift",
    criteo_csv_path: str | None = None,
    full_cohort: bool = False,
    standardize_clusters: bool = True,
    training_only_scaling: bool = True,
    raw_forest_inputs: bool = True,
    fit_cache_dir=None,
    clr_options=None,
    record_mu_timing=False,
):
    if _requires_leaf():
        min_leaf_size = int(min_leaf_size)
    treatment_cost = float(treatment_cost)
    if treatment_cost > 0:
        print(f"[run_sims] treatment_cost={treatment_cost} (net action selection enabled)")
    # --------------------------------------------------
    # Load dataset based on parameter
    # --------------------------------------------------

    if dataset not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {list(DATASET_LOADERS.keys())}")

    loader = DATASET_LOADERS[dataset]
    loader_options = {"full_cohort": True} if full_cohort else {}
    if dataset == "criteo":
        loader_options = dict(criteo_source=criteo_source, criteo_csv_path=criteo_csv_path)
    X, y, D = loader(sample_frac=sample_frac, seed=seed, target_col=target_col,
                     **mu_loader_options(dataset), **loader_options)

    # Cost affects decisions, never the gross outcomes or within-fold nuisance fits.
    # Restrict reuse to the DAS + uniform sweep (no second MST fold protocol).
    share = (cost_sweep() and fit_cache_dir and save_offline_data
             and set(ALGO_LIST) <= (set(DAS_ACTIONS) | {"uniform"}))
    score_args = (X, y, D, pilot_frac, mu_model_type, target_col, ope_mu_hparams,
                  save_offline_data, mu_crossfit_folds, n_folds_dams,
                  dams_inner_crossfit_folds, mst_n_folds_dams)
    if share:
        from importlib import import_module
        library = ("xgboost" if mu_model_type.startswith("xgboost") else
                   "lightgbm" if mu_model_type.startswith("lightgbm") else "sklearn")
        # Include the actual ordered cohort, even for custom local data files.
        key = (*score_args, _uses_dams(ALGO_LIST), import_module(library).__version__,
               mu_preprocessing(mu_model_type, target_col))
        with shared_fits(fit_cache_dir, dataset, target_col, seed):
            prepared = cached("cost-nuisance", key, lambda: _prepare_scores(*score_args))
    else:
        prepared = _prepare_scores(*score_args)
    (X_pilot, X_impl, D_pilot, D_impl, y_pilot, y_impl, mu_pilot_models,
     Gamma_pilot, impl_customer_id, mu_pilot_oof, gamma_impl, mu_impl,
     dams_folds, mst_dams_folds, timings) = prepared

    inputs = dict(
        fit_cache_dir=fit_cache_dir,
        clr_options=clr_options,
        dataset=dataset, seed=seed, mu_model_type=mu_model_type, ope_mu_hparams=ope_mu_hparams,
        X_pilot=X_pilot, D_pilot=D_pilot, y_pilot=y_pilot, Gamma_pilot=Gamma_pilot,
        X_impl=X_impl, D_impl=D_impl, y_impl=y_impl, mu_pilot_models=mu_pilot_models,
        dams_folds=dams_folds, mst_dams_folds=mst_dams_folds,
        # Only legacy checkpoints need the original Hillstrom feature transform.
        segment_scaler=(None if raw_forest_inputs else
                        segmentation_scaler(dataset, X_pilot if training_only_scaling else X)),
        training_only_scaling=training_only_scaling, target=target_col,
        standardize_clusters=standardize_clusters,
        mu_pilot_oof=mu_pilot_oof, value_type_dast=value_type_dast, value_type_dams=value_type_dams,
        action_method=action_method, min_leaf_size=min_leaf_size, n_folds_dams=n_folds_dams,
        logistic_action_c=logistic_action_c,
        policytree_config=policytree_config,
        mst_config=mst_config,
        mst_action_method=mst_action_method,
        mst_split_loss=mst_split_loss,
        treatment_cost=treatment_cost,
        save_offline_data=save_offline_data,
        common_time=timings["common_time"],
    )
    if record_mu_timing:
        inputs["mu_timing"] = {key: value for key, value in timings.items() if key != "common_time"}
    if share:
        # Keep the original precision for evaluation. Only the sidecar is float32.
        inputs["ope_mu_matrix"] = mu_impl
    offline = None
    if save_offline_data:
        offline = dict(
            impl_customer_id=impl_customer_id, D_impl=D_impl, y_impl=y_impl,
            D_cohort=np.asarray(D, dtype=int), y_cohort=np.asarray(y, dtype=float),
            cohort_size=len(X), gamma_impl=gamma_impl, mu_impl=mu_impl.astype(np.float32),
        )
    return inputs, offline


def run_single_experiment(*args, **kwargs):
    inputs, offline = _prepare_simulation(*args, **kwargs)
    common_time = inputs.pop("common_time")
    mu_timing = inputs.pop("mu_timing", None)
    sim_result, impl_actions = _evaluate_algorithm_group(ALGO_LIST, **inputs)
    sim_result["common_time"] = common_time
    if mu_timing is not None:
        _add_mu_timing(
            sim_result, mu_timing, action_method=inputs["action_method"],
            mst_action_method=inputs["mst_action_method"], crossfit=inputs["mu_pilot_oof"] is not None,
        )
    if offline is not None:
        _attach_sim_implementation(sim_result, impl_actions, **offline)

    print("\nResult for this run:")
    for k, v in sim_result.items():
        if k == "implementation":
            impl = v
            print(
                f"{k:20s}: n_impl={impl['n_impl']}, cohort_size={impl['cohort_size']}, "
                f"algos={list(impl['actions'].keys())}"
            )
            continue
        if isinstance(v, dict):
            print(f"{k:20s}: {v}")
        else:
            print(f"{k:20s}: {v}")

    return sim_result


def _evaluate_algorithm_group(algorithms, *, fit_cache_dir=None, defer_busy=False, **inputs):
    with shared_fits(fit_cache_dir, inputs["dataset"], inputs.get("target"), inputs["seed"],
                     defer_busy=defer_busy) as cache:
        result = _evaluate_policies(algorithms, **inputs)
        if cache and (cache.hits or cache.misses):
            print(f"[μ cache] seed={inputs['seed']} {algorithms}: "
                  f"{cache.hits} hits, {cache.misses} builds")
        return result


def _evaluate_policies(
    algorithms, *, dataset, seed, mu_model_type, ope_mu_hparams,
    X_pilot, D_pilot, y_pilot, Gamma_pilot, X_impl, D_impl, y_impl,
    mu_pilot_models, mu_pilot_oof, value_type_dast, value_type_dams,
    action_method, min_leaf_size, n_folds_dams, treatment_cost,
    save_offline_data, rng_state=None, logistic_action_c=DEFAULT_LOGISTIC_ACTION_C,
    dams_folds=None, mst_dams_folds=None, segment_scaler=None, target=None,
    standardize_clusters=True, training_only_scaling=True,
    policytree_config=None, mst_config=None, mst_action_method=DEFAULT_MST_ACTION_METHOD,
    clr_options=None, ope_mu_matrix=None, mst_split_loss="logistic",
):
    if rng_state is not None:
        np.random.set_state(rng_state)
    # K 个动作（0..K-1）
    action_K = Gamma_pilot.shape[1]
    actions_all = np.arange(action_K, dtype=int)

    # One simulation record → appended as experiment_data["results"][i]
    sim_result = {
        "seed": int(seed),
    }
    impl_actions = {}

    for algo in _algorithms_for_dataset(dataset, algorithms):
        sim_result[algo] = {}

    for algo, fixed_action in UNIFORM_BENCHMARKS[dataset].items():
        if algo not in sim_result:
            continue
        t0 = time.perf_counter()
        actions = np.full(len(D_impl), fixed_action, dtype=int)
        _finish_policy_timer(sim_result[algo], t0)
        _record_ope_scores(
            sim_result, algo, X_impl=X_impl, D_impl=D_impl, y_impl=y_impl,
            seg_labels_impl=np.arange(len(D_impl)), action_per_segment=actions,
            mu_models=mu_pilot_models, ope_mu_matrix=ope_mu_matrix,
        )
        if save_offline_data:
            _record_impl_action(impl_actions, algo, actions)
    
    
    # --------------------------------------------------
    # ---- Direct argmax benchmark (T-learner) ----
    # --------------------------------------------------
    
    if "t_learner" in algorithms:
        t0 = time.perf_counter()

        # ========== fit ==========
        t_models = fit_t_learner(
            X_pilot,
            D_pilot,
            y_pilot,
            K=action_K,
            model_type=mu_model_type,
            random_state=seed,
            mu_hparams=ope_mu_hparams, target=target,
        )

        mu_mat_impl_t = predict_mu_t_learner_matrix(
            t_models,
            X_impl,
        )

        a_hat_t = cost_adjusted_argmax_rows(
            mu_mat_impl_t, treatment_cost=treatment_cost,
        )
        seg_labels_impl_t = a_hat_t
        _finish_policy_timer(sim_result["t_learner"], t0)
        _record_ope_scores(
            sim_result,
            "t_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_t,
            action_per_segment=actions_all,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(impl_actions, "t_learner", seg_labels_impl_t)

    # --------------------------------------------------
    # ---- S-learner benchmark (single model mu(x,a) + argmax_a) ----
    # --------------------------------------------------
    if "s_learner" in algorithms:
        t0 = time.perf_counter()
        s_model = fit_s_learner(
            X_pilot,
            D_pilot,
            y_pilot,
            K=action_K,
            model_type=mu_model_type,
            random_state=seed,
            mu_hparams=ope_mu_hparams, target=target,
        )

        mu_mat_impl_s = predict_mu_s_learner_matrix(
            s_model,
            X_impl,
            K=action_K,
             
        )
        a_hat_s = cost_adjusted_argmax_rows(
            mu_mat_impl_s, treatment_cost=treatment_cost,
        )
        seg_labels_impl_s = a_hat_s
        _finish_policy_timer(sim_result["s_learner"], t0)
        _record_ope_scores(
            sim_result,
            "s_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_s,
            action_per_segment=actions_all,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(impl_actions, "s_learner", seg_labels_impl_s)

    # --------------------------------------------------
    # ---- X-learner benchmark (one-vs-control) ----
    # --------------------------------------------------
    if "x_learner" in algorithms:
        t0 = time.perf_counter()
        x_models = fit_x_learner(
            X_pilot=X_pilot,
            D_pilot=D_pilot,
            y_pilot=y_pilot,
            mu_pilot_models=mu_pilot_models,
             
            control_action=0,        # Hillstrom: 通常 0 是 control
            mu_model_type=mu_model_type,
            random_state=seed,
            mu_hparams=ope_mu_hparams,
            mu_pilot_oof=mu_pilot_oof,
        )

        # 2) predict individual best action on IMPLEMENTATION set
        a_hat_x, mu_hat_x = predict_best_action_x_learner(
            x_learner_models=x_models,
            X=X_impl,
            mu_pilot_models=mu_pilot_models,
             
        )
        a_hat_x = cost_adjusted_argmax_rows(
            mu_hat_x, treatment_cost=treatment_cost,
        )

        # 3) evaluate the individual actions with the shared policy evaluators
        # trick: treat each action as its own "segment id"
        seg_labels_impl_x = a_hat_x
        _finish_policy_timer(sim_result["x_learner"], t0)
        _record_ope_scores(
            sim_result,
            "x_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_x,
            action_per_segment=actions_all,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(impl_actions, "x_learner", seg_labels_impl_x)

    # --------------------------------------------------
    # ---- DR-learner benchmark (learn policy from Gamma labels) ----
    # --------------------------------------------------
    if "dr_learner" in algorithms:
        t0 = time.perf_counter()
        pi_vec = _get_propensity_per_action(D_pilot, actions_all, propensities=None)
        # 1) fit true DR-learner (CATE-style) on PILOT
        if action_K > 2:
            dr_model = fit_dr_learner_k_armed(
                X=X_pilot,
                D=D_pilot,
                y=y_pilot,
                K=action_K,
                pi=pi_vec,  # length K
                baseline=0,          # Hillstrom: 0 is control
                n_folds=3,
                mu_model_type=mu_model_type,
                tau_model_type=tau_model_type_from_mu(mu_model_type),
                mu_hparams=ope_mu_hparams, target=target,
            )

            # 2) predict individual best action on IMPLEMENTATION
            a_hat_dr, mu_hat_dr = dr_learner_policy_k_armed(dr_model, X_impl)
        
        elif action_K == 2:
            e = float(pi_vec[1])
            dr_model = fit_dr_learner_binary(
                X=X_pilot,
                D=D_pilot,
                y=y_pilot,

                e=e,  # P(D=1)
                n_folds=3,
                mu_model_type=mu_model_type,
                tau_model_type=tau_model_type_from_mu(mu_model_type),
                mu_hparams=ope_mu_hparams, target=target,
            )

            # 2) predict individual best action on IMPLEMENTATION
            a_hat_dr, mu_hat_dr = dr_learner_policy_binary(dr_model, X_impl)

        a_hat_dr = cost_adjusted_argmax_rows(
            mu_hat_dr, treatment_cost=treatment_cost,
        )
            
        # 3) evaluate with your unified OPE interface
        seg_labels_impl_dr = a_hat_dr.astype(int)
        _finish_policy_timer(sim_result["dr_learner"], t0)
        _record_ope_scores(
            sim_result,
            "dr_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_dr,
            action_per_segment=actions_all,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(impl_actions, "dr_learner", seg_labels_impl_dr)

    # Clustering fits a separate scaler on each training set, including DAMS folds.
    cluster_pilot, cluster_impl = X_pilot, X_impl
    tree_pilot, tree_impl = X_pilot, X_impl
    X_ope = X_impl
    if segment_scaler is not None and (not standardize_clusters or set(algorithms) - CLUSTER_ALGORITHMS):
        X_pilot = segment_scaler.transform(X_pilot)
        X_impl = segment_scaler.transform(X_impl)
    if not standardize_clusters:
        cluster_pilot, cluster_impl = X_pilot, X_impl

    if not training_only_scaling:
        tree_pilot, tree_impl = X_pilot, X_impl
    scale_logistic = training_only_scaling or dataset == "lazada"

    for forest_key, tree_count in CAUSAL_FOREST_VARIANTS.items():
        if forest_key not in algorithms:
            continue
        print(f"{forest_key} started")
        t0 = time.perf_counter()
        def forest_predictions():
            cf_model = fit_multiarm_causal_forest(
                X_pilot, y_pilot, D_pilot, action_levels=np.arange(action_K),
                num_trees=tree_count, seed=int(seed),
            )
            return predict_best_action_multiarm(cf_model, X_impl)[1]

        mu_hat_cf = cached("causal-forest", (X_pilot, y_pilot, D_pilot, X_impl,
                                             action_K, tree_count, seed), forest_predictions)
        a_hat_cf = cost_adjusted_argmax_rows(
            mu_hat_cf, treatment_cost=treatment_cost,
        )
        seg_labels_impl_cf = a_hat_cf.astype(int)      # (n,)
        _finish_policy_timer(sim_result[forest_key], t0)
        _record_ope_scores(
            sim_result,
            forest_key,
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_cf,
            action_per_segment=actions_all,
            mu_models=mu_pilot_models,
            
        )
        sim_result[forest_key]["num_trees"] = tree_count
        if save_offline_data:
            _record_impl_action(impl_actions, forest_key, seg_labels_impl_cf)
        print(f"{forest_key} finished")

    # --------------------------------------------------
    # 4a. KMeans
    # --------------------------------------------------
    kmeans_full_fits = {} if {"kmeans", "kmeans_dams"}.issubset(algorithms) else None
    if "kmeans" in algorithms:
        t0 = time.perf_counter()
        kmeans_seg, seg_labels_pilot_kmeans, best_M_kmeans = run_kmeans_segmentation(
            cluster_pilot, M_candidates=M_candidates, random_state=seed,
            standardize=standardize_clusters, full_fits=kmeans_full_fits,
        )
        sim_result["kmeans"]["best_M"] = best_M_kmeans
        sim_result["kmeans"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_kmeans))
        action_kmeans = estimate_segment_policy(
            kmeans_seg.transform(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_kmeans,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )  # shape (M_k,), each in {0,...,K-1}
        seg_labels_impl_kmeans = kmeans_seg.assign(cluster_impl)
        _finish_policy_timer(sim_result["kmeans"], t0)
        _record_ope_scores(
            sim_result,
            "kmeans",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_kmeans,
            action_per_segment=action_kmeans,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions, "kmeans", seg_labels_impl_kmeans, action_kmeans
            )
        print(
            f"KMeans - Segments: {sim_result['kmeans']['n_segments_pilot']}, "
            f"Actions: {action_kmeans}",
        )

    if "kmeans_dams" in algorithms:
        t0 = time.perf_counter()
        kmeans_dams_seg, seg_labels_pilot_kmeans_dams, best_M_kmeans_dams = (
            run_kmeans_dams_segmentation(
                cluster_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                full_fits=kmeans_full_fits,
                dams_folds=dams_folds,
                standardize=standardize_clusters,
                M_candidates=M_candidates,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                treatment_cost=treatment_cost,
            )
        )
        sim_result["kmeans_dams"]["best_M"] = best_M_kmeans_dams
        sim_result["kmeans_dams"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_kmeans_dams))
        
        action_kmeans_dams = estimate_segment_policy(
            kmeans_dams_seg.transform(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_kmeans_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_kmeans_dams = kmeans_dams_seg.assign(cluster_impl)
        _finish_cluster_dams_timer(
            sim_result["kmeans_dams"], t0, kmeans_full_fits, kmeans_dams_seg,
        )
        _record_ope_scores(
            sim_result,
            "kmeans_dams",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_kmeans_dams,
            action_per_segment=action_kmeans_dams,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "kmeans_dams",
                seg_labels_impl_kmeans_dams,
                action_kmeans_dams,
            )
        print(
            f"KMeans_DAMS - Segments: {sim_result['kmeans_dams']['n_segments_pilot']}, "
            f"Actions: {action_kmeans_dams}",
        )

    # --------------------------------------------------
    # 4b. GMM
    # --------------------------------------------------
    # Older parent processes can still spawn workers without the new settings.
    reuse_cluster_fits = os.environ.get("_DAS_REUSE_CLUSTER_FITS", os.environ.get("FAST_CLUSTERING")) == "1"
    covariance_type = os.environ.get("GMM_COVARIANCE_TYPE", "diag") if reuse_cluster_fits else "full"
    gmm_full_fits = {} if reuse_cluster_fits else None
    if "gmm" in algorithms:
        t0 = time.perf_counter()
        gmm_seg, seg_labels_pilot_gmm, best_M_gmm = run_gmm_segmentation(
            cluster_pilot,
            M_candidates=M_candidates,
            random_state=seed,
            standardize=standardize_clusters,
            covariance_type=covariance_type,
            full_fits=gmm_full_fits,
        )
        sim_result["gmm"]["best_M"] = best_M_gmm
        sim_result["gmm"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_gmm))
        
        action_gmm = estimate_segment_policy(
            gmm_seg.transform(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_gmm,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_gmm = gmm_seg.assign(cluster_impl)
        _finish_policy_timer(sim_result["gmm"], t0)
        _record_ope_scores(
            sim_result,
            "gmm",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_gmm,
            action_per_segment=action_gmm,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions, "gmm", seg_labels_impl_gmm, action_gmm
            )
        print(
            f"GMM - Segments: {sim_result['gmm']['n_segments_pilot']}, "
            f"Actions: {action_gmm}",
        )

    if "gmm_dams" in algorithms:
        t0 = time.perf_counter()
        gmm_dams_seg, seg_labels_pilot_gmm_dams, best_M_gmm_dams = (
            run_gmm_dams_segmentation(
                cluster_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                M_candidates,
                dams_folds=dams_folds,
                standardize=standardize_clusters,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                covariance_type=covariance_type,
                full_fits=gmm_full_fits,
                treatment_cost=treatment_cost,
            )
        )
        
        sim_result["gmm_dams"]["best_M"] = best_M_gmm_dams
        sim_result["gmm_dams"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_gmm_dams))
        
        action_gmm_dams = estimate_segment_policy(
            gmm_dams_seg.transform(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_gmm_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_gmm_dams = gmm_dams_seg.assign(cluster_impl)
        _finish_cluster_dams_timer(
            sim_result["gmm_dams"], t0, gmm_full_fits, gmm_dams_seg,
        )
        _record_ope_scores(
            sim_result,
            "gmm_dams",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_gmm_dams,
            action_per_segment=action_gmm_dams,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "gmm_dams",
                seg_labels_impl_gmm_dams,
                action_gmm_dams,
            )
        print(
            f"GMM_DAMS - Segments: {sim_result['gmm_dams']['n_segments_pilot']}, "
            f"Actions: {action_gmm_dams}",
        )

    # --------------------------------------------------
    # 4c. CLR
    # --------------------------------------------------
    clr_full_fits = {} if reuse_cluster_fits else None
    if "clr" in algorithms:
        t0 = time.perf_counter()
        clr_seg, seg_labels_pilot_clr, best_M_clr = run_clr_segmentation(
            cluster_pilot,
            D_pilot,
            y_pilot,
            M_candidates,
            random_state=seed,
            standardize=standardize_clusters,
            standardize_logistic=dataset == "lazada",
            full_fits=clr_full_fits,
            clr_options=clr_options,
        )
        sim_result["clr"]["standardize_logistic"] = standardize_clusters or dataset == "lazada"
        sim_result["clr"]["best_M"] = best_M_clr
        sim_result["clr"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_clr))
        
        action_clr = estimate_segment_policy(
            clr_seg.logistic_features(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_clr,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_clr = clr_seg.assign(cluster_impl)
        _finish_policy_timer(sim_result["clr"], t0)
        _record_ope_scores(
            sim_result,
            "clr",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_clr,
            action_per_segment=action_clr,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions, "clr", seg_labels_impl_clr, action_clr
            )
        print(
            f"CLR - Segments: {sim_result['clr']['n_segments_pilot']}, "
            f"Actions: {action_clr}",
        )

    if "clr_dams" in algorithms:
        t0 = time.perf_counter()
        clr_dams_seg, seg_labels_pilot_clr_dams, best_M_clr_dams = (
            run_clr_dams_segmentation(
                cluster_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                M_candidates,
                dams_folds=dams_folds,
                standardize=standardize_clusters,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                standardize_logistic=dataset == "lazada",
                full_fits=clr_full_fits,
                treatment_cost=treatment_cost,
                clr_options=clr_options,
            )
        )
        sim_result["clr_dams"]["standardize_logistic"] = standardize_clusters or dataset == "lazada"
        sim_result["clr_dams"]["best_M"] = best_M_clr_dams
        sim_result["clr_dams"]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_clr_dams))
        action_clr_dams = estimate_segment_policy(
            clr_dams_seg.logistic_features(cluster_pilot) if action_method == "logistic" else cluster_pilot,
            y_pilot, D_pilot, seg_labels_pilot_clr_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_clr_dams = clr_dams_seg.assign(cluster_impl)
        _finish_cluster_dams_timer(
            sim_result["clr_dams"], t0, clr_full_fits, clr_dams_seg,
        )
        _record_ope_scores(
            sim_result,
            "clr_dams",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_clr_dams,
            action_per_segment=action_clr_dams,
            mu_models=mu_pilot_models,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "clr_dams",
                seg_labels_impl_clr_dams,
                action_clr_dams,
            )
        print(
            f"CLR_DAMS - Segments: {sim_result['clr_dams']['n_segments_pilot']}, "
            f"Actions: {action_clr_dams}",
        )

    # --------------------------------------------------
    # 5–6. DAST
    # --------------------------------------------------
    for das_key, method in das_methods(algorithms, action_method).items():
        t0 = time.perf_counter()
        (
            tree_final,
            seg_labels_pilot_dast,
            best_M_dast,
            best_action_dast_pilot,
        ) = run_dast_dams(
            tree_pilot,
            D_pilot,
            y_pilot,
            Gamma_pilot,
            M_candidates,
            dams_folds=dams_folds,
            min_leaf_size=min_leaf_size,
            value_type_dast=value_type_dast,
            value_type_dams=value_type_dams,
            action_method=method,
            n_folds=n_folds_dams,
            treatment_cost=treatment_cost,
            logistic_action_c=logistic_action_c,
            standardize_logistic=scale_logistic,
            standardize_variance=training_only_scaling,
        )
        if method == "logistic":
            sim_result[das_key]["standardize_logistic"] = scale_logistic
        sim_result[das_key]["split_tie_stats"] = {
            "final": tree_final.tie_stats(),
            "dams_folds": tree_final.dams_fold_tie_stats,
        }
        sim_result[das_key]["best_M"] = best_M_dast
        sim_result[das_key]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_dast))
        sim_result[das_key]["n_leaves"] = len(tree_final._get_leaf_nodes())

        seg_labels_impl_dast = tree_final.assign(tree_impl)
        _finish_policy_timer(sim_result[das_key], t0)
        _record_ope_scores(
            sim_result,
            das_key,
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_dast,
            action_per_segment=best_action_dast_pilot,
            mu_models=mu_pilot_models, ope_mu_matrix=ope_mu_matrix,
            
        )
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                das_key,
                seg_labels_impl_dast,
                best_action_dast_pilot,
            )
        print(
            f"{das_key} - Segments: {sim_result[das_key]['n_leaves']}, "
            f"Actions: {best_action_dast_pilot}",
        )

    for mst_key in ("mst-dams", "mst"):
        if mst_key not in algorithms:
            continue
        t0 = time.perf_counter()
        if mst_key == "mst":
            if mst_config is None:
                raise ValueError("Missing MST parameters. Run python scripts/finetune/finetune_mst.py first.")
            config = mst_config
            tree_mst, seg_labels_pilot_mst = fit_mst_fixed(
                tree_pilot, D_pilot, y_pilot, standardize_logistic=scale_logistic,
                split_loss=mst_split_loss, **config,
            )
            sim_result[mst_key].update(config, action_method=mst_action_method)
            leaf_action_method = mst_action_method
        else:
            tree_mst, seg_labels_pilot_mst, best_M_mst = run_mst_dams(
                tree_pilot, D_pilot, y_pilot, Gamma_pilot, M_candidates,
                dams_folds=mst_dams_folds, split_loss=mst_split_loss,
                standardize_logistic=scale_logistic,
                legacy_variance_ties=not training_only_scaling,
                min_leaf_size=min_leaf_size, value_type_dams=value_type_dams,
                action_method=action_method, treatment_cost=treatment_cost,
                n_folds=len(mst_dams_folds) if mst_dams_folds is not None else n_folds_dams,
            )
            sim_result[mst_key]["best_M"] = best_M_mst
            leaf_action_method = action_method
        if mst_split_loss != "logistic":
            sim_result[mst_key]["split_loss"] = mst_split_loss
        action_mst = estimate_segment_policy(
            tree_mst.logistic_x, y_pilot, D_pilot, seg_labels_pilot_mst,
            method=leaf_action_method, Gamma=Gamma_pilot, treatment_cost=treatment_cost,
        )
        n_leaves = len(tree_mst._get_leaf_nodes())
        sim_result[mst_key]["n_segments_pilot"] = len(np.unique(seg_labels_pilot_mst))
        sim_result[mst_key]["n_leaves"] = n_leaves
        label = "MST" if mst_key == "mst" else "MST-DAMS"
        print(f"{label} - Segments: {n_leaves}, Actions: {action_mst}")

        seg_labels_impl_mst = tree_mst.assign(tree_impl)
        _finish_policy_timer(sim_result[mst_key], t0)
        _record_ope_scores(
            sim_result, mst_key, X_impl=X_ope, D_impl=D_impl, y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_mst, action_per_segment=action_mst,
            mu_models=mu_pilot_models,
        )
        if save_offline_data:
            _record_impl_action(impl_actions, mst_key, seg_labels_impl_mst, action_mst)

    # Policytree (R based) — individual policy: fit on pilot, predict per customer
    if "policytree" in algorithms:
        if policytree_config is None:
            raise ValueError("Missing Policy Tree parameters. Run python scripts/finetune/finetune_policytree.py first.")
        config = policytree_config
        t0 = time.perf_counter()
        def policy_predictions():
            diagnostics = {}
            actions = run_policytree_individual(
                X_pilot, y_pilot, D_pilot, X_impl, treatment_cost=treatment_cost,
                seed=int(seed), diagnostics=diagnostics, **config,
            )
            return actions, diagnostics

        action_impl_policytree, diagnostics = cached(
            "policytree", (X_pilot, y_pilot, D_pilot, X_impl, treatment_cost, seed, config),
            policy_predictions,
        )

        sim_result["policytree"].update(config)
        sim_result["policytree"].update(diagnostics)

        _finish_policy_timer(sim_result["policytree"], t0)
        # Treat each impl customer as their own "segment" for OPE reuse
        seg_labels_individual = np.arange(len(X_impl))
        _record_ope_scores(
            sim_result,
            "policytree",
            X_impl=X_ope,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_individual,
            action_per_segment=action_impl_policytree,
            mu_models=mu_pilot_models,
            
        )

        if save_offline_data:
            _record_impl_action(impl_actions, "policytree", action_impl_policytree)

        n_treated = int((action_impl_policytree > 0).sum())
        print(
            f"PolicyTree ({config}) - "
            f"Treated: {n_treated}/{len(action_impl_policytree)}, "
            f"Time: {sim_result['policytree']['time']:.2f} seconds"
        )

    return sim_result, impl_actions


def _param_equal(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            pass
    return a == b


def _upgrade_unused_lazada_mst(out_path, data, expected):
    """Upgrade an unstarted MST group in memory without renumbering cached groups."""
    saved = data["params"]
    if not expected.get("mst_standardize_logistic") or saved.get("mst_standardize_logistic"):
        return
    if data["results"] or saved.get("seeds"):
        raise ValueError(f"Cannot mix raw and standardized MST results in {out_path}")
    groups = saved.get("algorithm_groups")
    if groups:
        token = saved.get("group_cache_id")
        path = Path(out_path)
        cache = path.parent / f".{path.stem}.{token}.groups"
        for i, group in enumerate(groups):
            if not {"mst", "mst-dams"}.intersection(group):
                continue
            if any(cache.glob(f"*.{i}.part")):
                raise ValueError(f"Cannot mix raw and standardized MST parts in {cache}")
            if set(group) == {"mst", "mst-dams"}:
                groups[i] = ["mst-dams"]
                groups.append(["mst"])
    saved["mst_standardize_logistic"] = True
    if "mst_fixed_config" in expected:
        # Cached inputs predate any new tuning. Dispatch the checked config explicitly.
        saved["mst_fixed_config"] = expected["mst_fixed_config"]


def _upgrade_unused_mst_config(out_path, data, expected):
    saved = data["params"]
    if (expected.get("dataset") != "lazada" or expected.get("mst_split_loss") != "arm_bernoulli"
            or data["results"] or saved.get("seeds")):
        return
    change_loss = saved.get("mst_split_loss", "logistic") == "logistic"
    change_fixed = ("mst_fixed_config" in expected
                    and saved.get("mst_fixed_config") != expected["mst_fixed_config"])
    affected = {"mst", "mst-dams"} if change_loss else {"mst"} if change_fixed else set()
    groups = saved.get("algorithm_groups") or []
    indices = [index for index, group in enumerate(groups) if affected.intersection(group)]
    token = saved.get("group_cache_id")
    if not indices or not token:
        return
    path = Path(out_path)
    cache = path.parent / f".{path.stem}.{token}.groups"
    if not cache.is_dir() or any(
        any(cache.glob(f"*.{index}.part")) for index in indices
    ):
        return
    if change_loss:
        saved["mst_split_loss"] = "arm_bernoulli"
    if change_fixed:
        saved["mst_fixed_config"] = expected["mst_fixed_config"]


def _load_experiment_checkpoint(out_path: str, expected_params: dict) -> tuple[dict, bool]:
    """
    Load an existing checkpoint or return a fresh experiment_data dict.
    Returns (experiment_data, already_complete).
    """
    # Pre-CLI checkpoints omitted these keys; treat missing as historical hardcodes.
    _legacy_fold_defaults = {
        "split_tie_break": "original",
        "n_folds_dams": 5,
        "treatment_cost": 0.0,
        "logistic_action_c": DEFAULT_LOGISTIC_ACTION_C,
        "policytree_config": DEFAULT_POLICYTREE_CONFIG,
        "fast_clustering": False,
        "gmm_covariance_type": "full",
    }

    if not os.path.isfile(out_path):
        return {
            "params": dict(expected_params),
            "results": [],
        }, False

    experiment_data = _pkl_load(out_path)

    if not isinstance(experiment_data, dict):
        raise ValueError(f"Invalid checkpoint format in {out_path!r}.")
    if "params" not in experiment_data or "results" not in experiment_data:
        raise ValueError(f"Checkpoint missing params/results in {out_path!r}.")

    saved = experiment_data["params"]
    if saved.get("leaf_tie_break", "first") != "first":
        raise ValueError(f"Incompatible historical leaf rule in {out_path}")
    if saved.get("only_non_negative_split"):
        raise ValueError(f"Cannot resume restricted-gain checkpoint with unrestricted splits: {out_path}")
    _upgrade_unused_lazada_mst(out_path, experiment_data, expected_params)
    _upgrade_unused_mst_config(out_path, experiment_data, expected_params)
    # Keep the saved group order and membership: cached parts use group indices.
    # A resumed grouped run can also be throttled to one slot.
    saved_groups = saved.get("algorithm_groups")
    if (saved_groups and all(saved_groups)
            and sorted(algo for group in saved_groups for algo in group) == sorted(ALGO_LIST)):
        expected_params["algorithm_groups"] = saved_groups
    elif saved_groups is None and not saved.get("group_cache_id"):
        # A serial checkpoint contains only fully paired runs and has no
        # group-indexed partial files. All groups can start from those runs.
        saved["algorithm_groups"] = expected_params.get("algorithm_groups")
    mismatches = []
    saved_loss = saved.get("mst_split_loss", "logistic")
    current_loss = expected_params.get("mst_split_loss", "logistic")
    if saved_loss != current_loss:
        mismatches.append(f"mst_split_loss: checkpoint={saved_loss!r}, expected={current_loss!r}")
    for key, expected in expected_params.items():
        if key in {"seeds", "attempts_used", "mst_split_loss"}:
            continue
        if key in {"ope_mu_hparams", "dams_tie_break"} and key not in saved:
            # The historical values cannot be recovered from a mutable JSON file.
            continue
        if key == "criteo_source" and key not in saved:
            saved_val = "sklift"
        elif key not in saved and key in _legacy_fold_defaults:
            saved_val = _legacy_fold_defaults[key]
        else:
            saved_val = saved.get(key)
        if key == "split_tie_break" and saved_val == "covariate_variance":
            saved_val = "original"
        if key == "eval_methods" and isinstance(saved_val, (list, tuple)):
            saved_val = [method for method in saved_val if method != "dual_dr"]
        if key == "out_path":
            if normalize_main_pkl_path(str(saved_val or "")) != normalize_main_pkl_path(
                str(expected)
            ):
                mismatches.append(
                    f"{key}: checkpoint={saved_val!r}, expected={expected!r}"
                )
            continue
        if not _param_equal(saved_val, expected):
            mismatches.append(
                f"{key}: checkpoint={saved_val!r}, expected={expected!r}"
            )
    if mismatches:
        raise ValueError(
            f"Checkpoint params do not match current run ({out_path!r}):\n  "
            + "\n  ".join(mismatches)
        )

    n_done = len(experiment_data["results"])
    n_sim = int(saved.get("N_sim", expected_params["N_sim"]))
    # Backfill fold params onto legacy checkpoints so run_params.json stays complete.
    for key in _legacy_fold_defaults.keys() & expected_params.keys():
        saved.setdefault(key, expected_params[key])
    if "eval_methods" in expected_params:
        saved["eval_methods"] = expected_params["eval_methods"]
    if n_done >= n_sim:
        print(f"Checkpoint already complete ({n_done}/{n_sim}): {out_path}")
        return experiment_data, True

    attempts = int(saved.get("attempts_used", 0))
    print(
        f"Resuming checkpoint ({n_done}/{n_sim} results, "
        f"{attempts} attempts used): {out_path}"
    )
    return experiment_data, False


def _evaluate_cached_group(group, path, mst_config=None, *, defer_busy=False, mst_split_loss=None):
    inputs, _, rng_state = _pkl_load(path)
    if {"clr", "clr_dams"}.intersection(group) and "clr_options" not in inputs:
        # A running parent may spawn new workers after the CLR defaults change.
        cache = Path(path).parent
        checkpoint = cache.parent / (cache.name[1:].rsplit(".", 2)[0] + ".pkl")
        params = _pkl_load(checkpoint)["params"]
        inputs["clr_options"] = _clr_options(params)
    if mst_config is not None:
        inputs["mst_config"] = mst_config
    if mst_split_loss is not None:
        inputs["mst_split_loss"] = mst_split_loss
    inputs.pop("common_time", None)
    inputs.pop("mu_timing", None)
    # Inputs from already-running parents predate training-only cluster scaling.
    inputs.setdefault("standardize_clusters", False)
    inputs.setdefault("training_only_scaling", False)
    # Older workers stored the tie rule in their cached inputs.
    if (inputs.pop("only_non_negative_split", False)
            or inputs.pop("leaf_tie_break", "first") != "first"):
        raise ValueError(f"Incompatible cached DAST split rule in {path}")
    if inputs.pop("split_tie_break", "original") not in ("original", "covariate_variance"):
        raise ValueError(f"Incompatible cached DAST split rule in {path}")
    return _evaluate_algorithm_group(group, rng_state=rng_state, defer_busy=defer_busy, **inputs)


def _clr_options(params):
    return {
        "num_tries": params.get("clr_num_tries", DEFAULT_CLR_TRIES),
        "warm_start": params.get("clr_warm_start", DEFAULT_CLR_WARM_START),
    }


def _next_group_task(plan, completed, active, limits, failed, crashed, deferred=()):
    """Give each group a slot first, then prioritize the earliest outstanding seed."""
    candidates = []
    for group, done in completed.items():
        if group in crashed or len(active[group]) >= limits[group]:
            continue
        for index, seed in enumerate(plan):
            if (seed not in done and seed not in active[group] and seed not in failed
                    and (group, seed) not in deferred):
                candidates.append((len(active[group]), index, group, seed))
                break
    if not candidates:
        return None
    _, _, group, seed = min(candidates, key=lambda task: task[:2])
    return group, seed


def _run_independent_groups(data, options, jobs, seed_rng, fixed_seeds, max_attempts,
                            group_jobs=3, r_group_jobs=2):
    """Only the parent writes checkpoints. Workers share one prepared input per seed."""
    params = data["params"]
    groups = [tuple(group) for group in params["algorithm_groups"]]
    r_algorithms = {"policytree", *CAUSAL_FOREST_VARIANTS}
    limits = {
        group: min(group_jobs, r_group_jobs) if r_algorithms.intersection(group) else group_jobs
        for group in groups
    }
    total = params["N_sim"]
    output = Path(params["out_path"])
    token = params.setdefault("group_cache_id", uuid.uuid4().hex)
    cache = output.parent / f".{output.stem}.{token}.groups"
    cache.mkdir(exist_ok=True)
    for temporary in cache.glob("*.tmp"):
        temporary.unlink()
    plan = params.setdefault("seed_plan", list(params["seeds"]))
    params.setdefault("seed_draws", params["attempts_used"])
    failures = params.setdefault("seed_failures", {})
    paired = set(params["seeds"])
    active = {group: set() for group in groups}
    crashed = set()
    completed = {group: set(paired) for group in groups}

    def report():
        counts = {group: len(seeds) for group, seeds in completed.items()}
        states = {}
        for group in groups:
            if group in crashed:
                states[group] = "failed"
            elif active[group]:
                states[group] = "pending"
            elif counts[group] == total:
                states[group] = "complete"
        workers = {group: len(seeds) for group, seeds in active.items()}
        simulation_progress(data, group_states=states, group_counts=counts, group_workers=workers)

    def save():
        _save_experiment_checkpoints(
            str(output), params.get("stz_path"), data,
            save_offline_data=options["save_offline_data"],
        )
        report()

    def part(seed, group):
        return cache / f"{seed}.{groups.index(group)}.part"

    def discard(seed):
        for group in groups:
            part(seed, group).unlink(missing_ok=True)
        (cache / f"{seed}.inputs").unlink(missing_ok=True)

    def publish(seed):
        row = {"seed": seed}
        actions = {}
        for group in groups:
            result, group_actions = _pkl_load(part(seed, group))
            expected = set(_algorithms_for_dataset(params["dataset"], group))
            if result["seed"] != seed or set(result) - {"seed"} != expected:
                raise ValueError(f"Unexpected seed or algorithms in {part(seed, group)}")
            if options["save_offline_data"] and set(group_actions) != expected:
                raise ValueError(f"Missing or unexpected actions in {part(seed, group)}")
            row.update(result)
            actions.update(group_actions)
        seed_inputs, offline, _ = _pkl_load(cache / f"{seed}.inputs")
        if "common_time" in seed_inputs:
            row["common_time"] = seed_inputs["common_time"]
        if "mu_timing" in seed_inputs:
            _add_mu_timing(
                row, seed_inputs["mu_timing"], action_method=seed_inputs["action_method"],
                mst_action_method=seed_inputs["mst_action_method"],
                crossfit=seed_inputs["mu_pilot_oof"] is not None,
            )
        if options["save_offline_data"]:
            _attach_sim_implementation(row, actions, **offline)
        data["results"].append(row)
        data["results"].sort(key=lambda r: plan.index(r["seed"]))
        params["seeds"] = [r["seed"] for r in data["results"]]
        paired.add(seed)
        failures.pop(str(seed), None)
        save()
        discard(seed)
        print(f"[SIM {len(paired)}/{total}] paired seed={seed} → {output}")

    # Inputs may have been prepared after the latest paired checkpoint.
    cached = {seed for seed in plan if (cache / f"{seed}.inputs").exists()}
    params["attempts_used"] = max(params["attempts_used"], len(paired | cached))

    # Recover partial groups, including a crash between the last part and publication.
    for seed in plan:
        if seed in paired or seed not in cached:
            discard(seed)
            continue
        for group in groups:
            if part(seed, group).exists():
                completed[group].add(seed)
        if all(seed in completed[group] for group in groups):
            publish(seed)

    while len(paired) < total:
        if fixed_seeds is not None:
            plan[:] = fixed_seeds
        else:
            while len(plan) < total and params["seed_draws"] < max_attempts:
                seed = seed_rng.randint(0, 1_000_000)
                params["seed_draws"] += 1
                if seed not in plan and str(seed) not in failures:
                    plan.append(seed)
            if len(plan) == len(paired):
                raise RuntimeError(f"Exceeded {max_attempts} attempts, saved {len(paired)}/{total}")
        save()  # Persist the full order before any group can advance.
        failed = set()
        # One process per slot isolates native crashes. A slot can serve any group.
        running = {}
        idle = []
        restarted = set()
        # A deferred task owns neither a slot nor a .part file. Its original
        # .inputs (including the RNG state) is also sufficient after a restart.
        deferred = {}
        next_probe = 0.

        def fail(seed, exc):
            traceback.print_exc()
            failed.add(seed)
            failures[str(seed)] = f"{type(exc).__name__}: {exc}"

        def submit(group, seed):
            path = cache / f"{seed}.inputs"
            if not path.exists():
                params["attempts_used"] += 1
                try:
                    inputs, offline = _prepare_simulation(seed=seed, **options)
                except Exception as exc:
                    fail(seed, exc)
                    return
                _pkl_dump(path, (inputs, offline, np.random.get_state()), compresslevel=1)
            if idle:
                pool = idle.pop()
            else:
                pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
            try:
                kwargs = {"defer_busy": True} if options.get("fit_cache_dir") else {}
                if "mst" in group and params.get("mst_standardize_logistic"):
                    kwargs["mst_config"] = params["mst_fixed_config"]
                if params.get("mst_split_loss") and {"mst", "mst-dams"}.intersection(group):
                    kwargs["mst_split_loss"] = params["mst_split_loss"]
                future = pool.submit(_evaluate_cached_group, group, path, **kwargs)
            except BaseException:
                pool.shutdown(wait=False)
                raise
            running[future] = (group, seed, pool)
            active[group].add(seed)

        try:
            while True:
                if deferred and time.monotonic() >= next_probe:
                    for task, lock in list(deferred.items()):
                        if task[0] in crashed or task[1] in failed or not fit_lock_busy(lock):
                            del deferred[task]
                    next_probe = time.monotonic() + 0.5
                while len(running) < jobs:
                    task = _next_group_task(plan, completed, active, limits, failed, crashed, deferred)
                    if task is None:
                        break
                    submit(*task)
                # Keep slots available for retry without spawning a new process per probe.
                while len(idle) > len(deferred):
                    idle.pop().shutdown(wait=False)
                report()
                timeout = None
                if deferred and len(running) < jobs:
                    timeout = max(0., next_probe - time.monotonic())
                    if not running:
                        time.sleep(timeout)
                        continue
                if not running:
                    break
                ready, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in ready:
                    group, seed, pool = running.pop(future)
                    active[group].remove(seed)
                    try:
                        result = future.result()
                    except FitBusy as busy:
                        deferred[group, seed] = busy.args[0]
                        idle.append(pool)
                        continue
                    except BrokenProcessPool:
                        pool.shutdown(wait=False)
                        if (group, seed) in restarted:
                            crashed.add(group)
                            traceback.print_exc()
                        else:
                            restarted.add((group, seed))
                            print(f"[WARN] Restarting {group} for seed={seed}")
                        continue
                    except Exception as exc:
                        fail(seed, exc)
                        idle.append(pool)
                        continue
                    idle.append(pool)
                    _pkl_dump(part(seed, group), result, compresslevel=1)
                    completed[group].add(seed)
                    if all(seed in completed[g] for g in groups):
                        publish(seed)
        finally:
            for _, _, pool in running.values():
                pool.shutdown(cancel_futures=True)
            for pool in idle:
                pool.shutdown(wait=False)

        if crashed:
            save()
            raise RuntimeError(f"Workers crashed twice: {crashed}. Resume from saved groups.")
        if fixed_seeds is not None:
            if failed:
                save()
                print(f"[WARN] Unpaired reference seeds: {sorted(failed)}")
            break
        # Replace a failed random seed for every group, never independently.
        for seed in failed:
            plan.remove(seed)
            for done in completed.values():
                done.discard(seed)
            discard(seed)
        if failed:
            save()
    if len(paired) == total:
        cache.rmdir()
        print(f"ALL SIMULATIONS DONE. Results saved in {output}")


def run_multiple_experiments(
    N_sim,
    sample_frac,
    pilot_frac,
    train_frac,
    out_path,
    dataset,
    target_col,
    mu_model_type,
    value_type_dast,
    value_type_dams,
    seed_sequence,
    action_method,
    save_offline_data=True,
    n_folds_dams=5,
    mu_hparams_json=None,
    ope_mu_hparams=None,
    *,
    min_leaf_size: int | None,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    policytree_config: dict | None = None,
    mst_config: dict | None = None,
    mst_action_method: str = DEFAULT_MST_ACTION_METHOD,
    mst_split_loss: str = "logistic",
    mu_crossfit_folds: int | None = None,
    dams_inner_crossfit_folds: int | None = None,
    mst_n_folds_dams: int | None = None,
    treatment_cost: float = 0.0,
    reuse_seeds: list[int] | None = None,
    reuse_seeds_from: str | None = None,
    criteo_source: str = "sklift",
    criteo_csv_path: str | None = None,
    algo_jobs: int = 1,
    group_jobs: int = 3,
    r_group_jobs: int = 2,
    full_cohort: bool = False,
    gmm_covariance_type: str | None = None,
    record_mu_timing: bool = False,
):
    if mu_crossfit_folds is not None and mu_crossfit_folds < 2:
        raise ValueError("mu_crossfit_folds must be >= 2.")
    if _requires_leaf():
        min_leaf_size = int(min_leaf_size)
    treatment_cost = float(treatment_cost)
    _set_thread_env(1)
    max_attempts = int(N_sim) * 5
    out_path = normalize_main_pkl_path(out_path)
    stz_path = resolve_stz_pkl_path(out_path) if save_offline_data else None
    if dataset == "criteo" and criteo_source == "local":
        criteo_csv_path = os.path.abspath(os.path.expanduser(criteo_csv_path or
            os.path.join(os.path.dirname(__file__), "data", "criteo10.csv.gz")))

    data_split = split_metadata(dataset, full_cohort=full_cohort)
    selected_size = cohort_size(dataset, sample_frac, full_cohort=full_cohort)
    if reuse_seeds_from is not None and reuse_seeds is None:
        reference = _pkl_load(reuse_seeds_from)
        params = reference["params"]
        for key, value in (
            ("dataset", dataset), ("target_col", target_col),
            ("sample_frac", sample_frac), ("pilot_frac", pilot_frac),
        ):
            if not _param_equal(params.get(key), value):
                raise ValueError(f"Seed reference {reuse_seeds_from} has incompatible {key}")
        reference_has_tuning = bool((params.get("data_split") or {}).get("includes_tuning_rows"))
        if full_cohort != reference_has_tuning:
            raise ValueError(f"Seed reference {reuse_seeds_from} uses a different experiment cohort")
        if dataset == "lazada" and params.get("data_split") != data_split:
            raise ValueError(f"Seed reference {reuse_seeds_from} uses a different Lazada partition")
        reuse_seeds = [row["seed"] for row in reference["results"]]
        if params.get("seeds", reuse_seeds) != reuse_seeds:
            raise ValueError(f"Successful seeds disagree with results in {reuse_seeds_from}")

    fixed_seeds = None
    if reuse_seeds is not None:
        fixed_seeds = [int(s) for s in reuse_seeds]
        if len(fixed_seeds) < int(N_sim):
            raise ValueError(
                f"reuse_seeds has {len(fixed_seeds)} entries but N_sim={N_sim}"
            )
        fixed_seeds = fixed_seeds[: int(N_sim)]
        if len(set(fixed_seeds)) != len(fixed_seeds):
            raise ValueError("Duplicate seeds in the requested reference runs")
        print(f"Reusing {len(fixed_seeds)} seeds from {reuse_seeds_from}")

    saved_params = _pkl_load(out_path)["params"] if os.path.isfile(out_path) else None
    reuse_cluster_fits = saved_params is None or saved_params.get("fast_clustering", False)
    if saved_params is None:
        covariance_type = gmm_covariance_type or "diag"
    else:
        covariance_type = gmm_covariance_type or saved_params.get("gmm_covariance_type", "full")
    if covariance_type not in {"full", "diag"}:
        raise ValueError("GMM covariance type must be full or diag")
    expected_params = {
        "split_tie_break": "original",
        "fast_clustering": reuse_cluster_fits,
        "gmm_covariance_type": covariance_type,
        "data_split": data_split,
        "cohort_size": selected_size,
        "value_type": value_type_dast,
        "seed_sequence": seed_sequence,
        "sample_frac": sample_frac,
        "pilot_frac": pilot_frac,
        "train_frac": train_frac,
        "N_sim": int(N_sim),
        "dataset": dataset,
        "target_col": target_col,
        "mu_model_type": mu_model_type,
        "meta_learner_mu_model_type": mu_model_type,
        "treatment_cost": float(treatment_cost),
        "n_folds_dams": int(n_folds_dams),
        "action_method": action_method,
        "mu_crossfit_folds": mu_crossfit_folds,
        "mu_hparams_json": mu_hparams_json,
        "ope_mu_hparams": json_safe(ope_mu_hparams or {}),
        "mu_preprocessing": mu_preprocessing(mu_model_type, target_col),
        "dams_tie_break": DAMS_TIE_BREAK,
        "out_path": out_path,
        "ALGO_LIST": _algorithms_for_dataset(dataset),
        "eval_methods": list(eval_methods),
        "M_candidates": list(M_candidates),
        "treatment_action_order": _treatment_action_order_for_dataset(dataset),
        "reuse_seeds_from": reuse_seeds_from,
        "reuse_seeds": list(fixed_seeds) if fixed_seeds is not None else None,
        "seeds": [],
        "attempts_used": 0,
    }
    if min(algo_jobs, group_jobs, r_group_jobs) < 1:
        raise ValueError("Concurrency limits must be positive")
    if mu_model_type == "lightgbm_clf":
        expected_params["lightgbm_clf_scale_pos_weight"] = LIGHTGBM_CLASSIFIER_POS_WEIGHT
    if saved_params is None or saved_params.get("raw_forest_inputs"):
        expected_params["raw_forest_inputs"] = True
    elif dataset == "hillstrom" and ({"policytree"} | set(CAUSAL_FOREST_VARIANTS)).intersection(ALGO_LIST):
        print("[RESUME] Preserving the checkpoint's Hillstrom forest scaling.")
    # Resume old runs with their original feature geometry, including cached seeds.
    if saved_params is None or saved_params.get("training_only_scaling"):
        expected_params["training_only_scaling"] = True
        if "mst-dams" in ALGO_LIST:
            expected_params["mst_pruning_tie_break"] = "first"
    else:
        print("[RESUME] Preserving legacy tree scaling and pruning for this checkpoint.")
    if CLUSTER_ALGORITHMS.intersection(ALGO_LIST):
        if saved_params is None or saved_params.get("standardize_clusters"):
            expected_params["standardize_clusters"] = True
        else:
            print("[RESUME] Using the checkpoint's legacy clustering scale.")
    if _uses_dams(ALGO_LIST):
        expected_params["dams_mu_protocol"] = DAMS_MU_PROTOCOL
        expected_params["dams_inner_crossfit_folds"] = dams_inner_crossfit_folds
    expected_params["algorithm_groups"] = _algorithm_groups(ALGO_LIST) if algo_jobs > 1 else None
    if any(key in DAS_ACTIONS for key in ALGO_LIST):
        expected_params["dast_action_methods"] = das_methods(ALGO_LIST, action_method)
    if "logistic" in das_methods(ALGO_LIST, action_method).values():
        expected_params["logistic_action_c"] = logistic_action_c
    if "policytree" in ALGO_LIST:
        if policytree_config is None:
            raise ValueError("Missing Policy Tree parameters. Run python scripts/finetune/finetune_policytree.py first.")
        expected_params["policytree_config"] = policytree_config
    if (expected_params.get("training_only_scaling") or dataset == "lazada") and {"mst", "mst-dams"}.intersection(ALGO_LIST):
        expected_params["mst_standardize_logistic"] = True
    if "mst-dams" in ALGO_LIST:
        expected_params["mst_grow_protocol"] = "deterministic_depth_reuse"
        if mst_n_folds_dams is not None:
            expected_params["mst_n_folds_dams"] = mst_n_folds_dams
    if mst_split_loss != "logistic" and {"mst", "mst-dams"}.intersection(ALGO_LIST):
        expected_params["mst_split_loss"] = mst_split_loss
    if "mst" in ALGO_LIST:
        if mst_config is None:
            raise ValueError("Missing MST parameters. Run python scripts/finetune/finetune_mst.py first.")
        expected_params["mst_fixed_config"] = mst_config
        expected_params["mst_action_method"] = mst_action_method
    if ("logistic" in das_methods(ALGO_LIST, action_method).values()
            or ("mst" in ALGO_LIST and mst_action_method == "logistic")
            or (action_method == "logistic" and set(ALGO_LIST) & {
                "mst-dams", "kmeans", "kmeans_dams", "gmm", "gmm_dams", "clr", "clr_dams"
            })):
        # Keep the checkpoint key to reject resumes with the previous cutoff.
        expected_params["logistic_min_per_arm_class"] = 0
    if _requires_leaf():
        expected_params["min_leaf_size"] = min_leaf_size
    if dataset == "criteo":
        expected_params["criteo_source"] = criteo_source
        if criteo_source == "local":
            expected_params["criteo_csv_path"] = criteo_csv_path
    experiment_data, already_complete = _load_experiment_checkpoint(
        out_path, expected_params
    )
    os.environ["_DAS_REUSE_CLUSTER_FITS"] = "1" if reuse_cluster_fits else "0"
    os.environ["GMM_COVARIANCE_TYPE"] = covariance_type
    if fixed_seeds is not None:
        completed = [row["seed"] for row in experiment_data["results"]]
        completed_set = set(completed)
        if completed != experiment_data["params"]["seeds"] or completed != [
            seed for seed in fixed_seeds if seed in completed_set
        ]:
            raise ValueError(f"Checkpoint seeds do not match the reference order: {out_path}")
        # Retry missing seeds once per invocation, including failures from older runs.
        pending = iter(seed for seed in fixed_seeds if seed not in completed_set)
        seed_order = {seed: i for i, seed in enumerate(fixed_seeds)}
        failures = experiment_data["params"].setdefault("seed_failures", {})
    experiment_data["params"]["out_path"] = out_path
    if dataset == "criteo":
        experiment_data["params"].setdefault("criteo_source", criteo_source)
    if stz_path:
        experiment_data["params"]["stz_path"] = stz_path
    if save_offline_data and stz_path and os.path.isfile(stz_path):
        _merge_stz_into_results(experiment_data, _pkl_load(stz_path))
    json_path = write_run_params_json(out_path, experiment_data["params"])
    simulation_progress(experiment_data)
    if json_path is not None:
        print(f"Wrote run params → {json_path}")
    if already_complete:
        return

    if not experiment_data["results"]:
        experiment_data["params"].setdefault("seeds", [])
        experiment_data["params"].setdefault("attempts_used", 0)
    # 续跑时保留已有 seeds / attempts_used / results；新跑时 expected_params 已写入 params

    print("Experiment parameters:")
    for k, v in experiment_data["params"].items():
        # seeds 太长，打印时折叠
        if k == "seeds":
            print(f"  {k:15s}: <successful seeds, filled as runs complete>")
        else:
            print(f"  {k:15s}: {v}")

    # Random runs draw replacements. Paired runs only use the reference list.
    attempts_used = int(experiment_data["params"].get("attempts_used", 0))
    seed_rng = random if seed_sequence is None else random.Random(seed_sequence)
    if fixed_seeds is None and seed_sequence is not None:
        for _ in range(experiment_data["params"].get("seed_draws", attempts_used)):
            seed_rng.randint(0, 1_000_000)

    options = dict(
        fit_cache_dir=os.environ.get("MU_CACHE_DIR", ".mu_cache") or None,
        record_mu_timing=record_mu_timing,
        clr_options=_clr_options(experiment_data["params"]),
        standardize_clusters=expected_params.get("standardize_clusters", False),
        training_only_scaling=expected_params.get("training_only_scaling", False),
        raw_forest_inputs=expected_params.get("raw_forest_inputs", False),
        sample_frac=sample_frac,
        pilot_frac=pilot_frac,
        train_frac=train_frac,
        dataset=dataset,
        target_col=target_col,
        mu_model_type=mu_model_type,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        save_offline_data=save_offline_data,
        action_method=action_method,
        n_folds_dams=n_folds_dams,
        ope_mu_hparams=ope_mu_hparams,
        min_leaf_size=min_leaf_size,
        logistic_action_c=logistic_action_c,
        policytree_config=expected_params.get("policytree_config"),
        mst_config=expected_params.get("mst_fixed_config"),
        mst_action_method=mst_action_method,
        mst_split_loss=mst_split_loss,
        mu_crossfit_folds=mu_crossfit_folds,
        dams_inner_crossfit_folds=dams_inner_crossfit_folds,
        mst_n_folds_dams=mst_n_folds_dams,
        treatment_cost=treatment_cost,
        criteo_source=criteo_source,
        criteo_csv_path=criteo_csv_path,
        full_cohort=full_cohort,
    )
    if experiment_data["params"].get("algorithm_groups"):
        return _run_independent_groups(
            experiment_data, options, algo_jobs, seed_rng, fixed_seeds, max_attempts,
            group_jobs, r_group_jobs,
        )

    while len(experiment_data["results"]) < N_sim:
        if fixed_seeds is None and attempts_used >= max_attempts:
            experiment_data["params"]["attempts_used"] = attempts_used
            _save_experiment_checkpoints(
                out_path, stz_path, experiment_data, save_offline_data=save_offline_data
            )
            raise RuntimeError(
                f"Exceeded max_attempts={max_attempts} (completed runs); "
                f"only {len(experiment_data['results'])}/{N_sim} successes. "
                f"Partial results saved to {out_path!r}."
            )
        if fixed_seeds is None:
            seed = seed_rng.randint(0, 1_000_000)
        else:
            seed = next(pending, None)
            if seed is None:
                print(f"[WARN] Saved {len(experiment_data['results'])}/{N_sim} runs. "
                      f"Failed reference seeds: {list(failures)}")
                return
        attempts_used += 1
        experiment_data["params"]["attempts_used"] = attempts_used
        try:
            res = run_single_experiment(seed=int(seed), **options)
        except Exception as exc:
            traceback.print_exc()
            if fixed_seeds is not None:
                failures[str(seed)] = f"{type(exc).__name__}: {exc}"
                print(f"[WARN] Skipping failed reference seed {seed}")
        else:
            experiment_data["results"].append(res)
            experiment_data["params"]["seeds"].append(int(seed))
            if fixed_seeds is not None:
                failures.pop(str(seed), None)
                experiment_data["results"].sort(key=lambda row: seed_order[row["seed"]])
                experiment_data["params"]["seeds"].sort(key=seed_order.get)

        _save_experiment_checkpoints(
            out_path, stz_path, experiment_data, save_offline_data=save_offline_data
        )
        simulation_progress(experiment_data)
        print(f'[SIM {len(experiment_data["results"])}/{N_sim}] saved → {out_path}')
        print("-" * 60)

    print("\nALL SIMULATIONS DONE.")
    print(f"Results saved in '{out_path}'")
    if stz_path:
        print(f"STZ sidecar saved in '{stz_path}'")


def main(*, save_offline_data: bool = True, record_mu_timing: bool = False):
    import argparse

    parser = argparse.ArgumentParser(
        description="Run multiple multi-action segmentation experiments"
    )
    parser.add_argument(
        "--outpath",
        type=str,
        default=None,
        help="Output pkl path",
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        choices=DATASET_LOADERS,
        help="Dataset to use (default: criteo)",
    )
    
    parser.add_argument(
        "--target",
        type=str,
        help="Target column",
    )

    parser.add_argument(
        "--sample_frac",
        type=float, required=True, help="Fraction of the experiment partition",
    )

    parser.add_argument(
        "--full-cohort", action="store_true",
        help="Use all Hillstrom rows, including the tuning partition. Requires --sample_frac 1.",
    )

    parser.add_argument(
        "--pilot_frac",
        type=float,
        default=0.2,
        help="Fraction of data used as pilot set (default: 0.2)",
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
    
    # add seed_sequence if needed
    parser.add_argument(
        "--seed_sequence",
        type=int,
        help="Seed sequence for reproducibility",
    )
    parser.add_argument(
        "--reuse_seeds_from",
        help="Use successful seeds in order from this experiment checkpoint.",
    )

    parser.add_argument(
        "--action_method",
        type=str,
        choices=["diff_in_means", "gamma", "logistic"],
        default="diff_in_means",
        help="Action method for legacy DAST and segment baselines other than fixed-depth MST.",
    )
    parser.add_argument(
        "--mst-split-loss", choices=["logistic", "arm_bernoulli"], default="logistic",
        help="Split loss for MST and MST-DAMS.",
    )
    parser.add_argument(
        "--mst-action-method",
        choices=["diff_in_means", "gamma", "logistic"],
        default=DEFAULT_MST_ACTION_METHOD,
        help="Leaf action estimator for fixed-depth MST (default: logistic).",
    )

    parser.add_argument(
        "--N-sim",
        "--N_sim",
        type=int,
        default=100,
        dest="N_sim",
        help="Number of successful simulation runs (default: 100)",
    )

    parser.add_argument(
        "--n_folds_dams",
        type=int,
        default=5,
        help="Number of folds for DAMS M-selection, including MST (default: 5).",
    )

    parser.add_argument(
        "--treatment_cost",
        type=float,
        default=0.0,
        help="Per-unit implementation cost c for action selection and DAST/DAMS (default: 0)",
    )
    parser.add_argument(
        "--mu-crossfit-folds", "--mu_crossfit_folds", type=int,
        help="Cross-fit pilot outcome models with K folds (K >= 2; disabled by default)",
    )

    add_dams_inner_crossfit_argument(parser)
    parser.add_argument("--mst-dams-folds", type=int, help="Override the DAMS fold count for MST only.")

    parser.add_argument(
        "--algo-jobs", type=int, default=1,
        help="Maximum concurrent (algorithm group, seed) tasks per sample size.",
    )
    parser.add_argument(
        "--group-jobs", type=int, default=3,
        help="Maximum concurrent seeds per algorithm group.",
    )
    parser.add_argument(
        "--r-group-jobs", type=int, default=2,
        help="Additional per-group cap for PolicyTree and Causal Forest.",
    )
    parser.add_argument(
        "--algo_list",
        nargs="+",
        default=None,
        help=(
            "Algorithms to run (space-separated). "
            "Default: module ALGO_LIST. Example: "
            "--algo_list dast-logistic-action dast-dim-action dast-dr-action mst-dams mst uniform. 'uniform' adds the dataset's benchmark policies."
        ),
    )

    parser.add_argument(
        "--mu_hparams_json",
        type=str,
        default=None,
        help="Optional JSON path within hparams_jan. Defaults to hparams_jan/{dataset}/{target}.json.",
    )

    parser.add_argument("--criteo_source", choices=["sklift", "local"], default="sklift",
                        help="Criteo: original 10%% data through sklift or a local CSV")
    parser.add_argument("--criteo_csv_path", default=None, help="Existing Criteo 10%% CSV(.gz) for local mode")
    parser.add_argument("--gmm-covariance-type", choices=("full", "diag"),
                        help="GMM covariance for both variants (new experiments default to diag)")

    args = parser.parse_args()

    if args.dataset == "lazada":
        if args.target is None:
            args.target = "response"
        elif args.target != "response":
            parser.error("--dataset lazada uses --target response")
    if args.full_cohort and (args.dataset != "hillstrom" or args.sample_frac != 1.0):
        parser.error("--full-cohort requires --dataset hillstrom --sample_frac 1")
    if args.treatment_cost < 0:
        parser.error("--treatment_cost must be >= 0")
    if args.mu_crossfit_folds is not None and args.mu_crossfit_folds < 2:
        parser.error("--mu-crossfit-folds must be >= 2")

    if args.mst_dams_folds is not None and args.mst_dams_folds < 1:
        parser.error("--mst-dams-folds must be positive")

    if min(args.algo_jobs, args.group_jobs, args.r_group_jobs) < 1:
        parser.error("--algo-jobs, --group-jobs and --r-group-jobs must be positive integers")

    if args.algo_list is not None:
        for name in args.algo_list:
            if name == "mst_fixed":
                parser.error("Use mst for fixed-depth MST, or mst-dams for MST with DAMS.")
            if name.startswith("causal_forest") and name not in CAUSAL_FOREST_VARIANTS:
                parser.error("Choose causal_forest_100 or causal_forest_1000.")
            if name.startswith("dast-") and name not in DAS_ACTIONS:
                parser.error(f"Unknown DAS variant {name!r}. Choose from {list(DAS_ACTIONS)}")
        ALGO_LIST[:] = list(dict.fromkeys(DAMS_CLI_ALIASES.get(name, name) for name in args.algo_list))
        print(f"Using --algo_list: {ALGO_LIST}")

    pilot_frac = args.pilot_frac  # fraction of data for pilot
    train_frac = 0.7  # 70% pilot for training
    
    if args.seed_sequence is not None and args.reuse_seeds_from is None:
        print(f"Using fixed sequence seed: {args.seed_sequence}")

    # Keep tuned hyperparameters fixed across the cost sweep.
    hparams_cost = 0.0
    mu_hparams_path, ope_mu_hparams, _, min_leaf_size, args.value_type = resolve_experiment_hparams(
        dataset=args.dataset,
        target=args.target,
        mu_model_type=args.mu_model_type,
        value_type=args.value_type,
        explicit_path=args.mu_hparams_json,
        require_leaf=_requires_leaf(),
        treatment_cost=hparams_cost,
    )
    print(f"  value_type: {args.value_type}")
    mst_config = None
    if "mst" in ALGO_LIST:
        mst_config = load_mst_config(mu_hparams_path, split_loss=args.mst_split_loss)
        print(f"  MST: {mst_config}, action_method={args.mst_action_method}")
    print(f"Loaded permanent hparams from {mu_hparams_path}")
    print(f"  shared outcome model ({args.mu_model_type}): {ope_mu_hparams}")
    if min_leaf_size is not None:
        print(f"  min_leaf_size: {min_leaf_size}")
    logistic_action_c = DEFAULT_LOGISTIC_ACTION_C
    if "logistic" in das_methods(ALGO_LIST, args.action_method).values():
        key = logistic_action_key(args.mu_model_type, args.value_type, args.value_type,
                                  hparams_cost, min_leaf_size, args.n_folds_dams, M_candidates)
        logistic_action_c = load_logistic_action_c(mu_hparams_path, key)
        print(f"  DAST Logistic action C: {logistic_action_c:g}")
    policytree_config = None
    if "policytree" in ALGO_LIST:
        policytree_config = load_policytree_config(mu_hparams_path)
        print(f"  Policy Tree: {policytree_config}")
    run_multiple_experiments(
        N_sim=args.N_sim,
        sample_frac=args.sample_frac,
        pilot_frac=pilot_frac,
        train_frac=train_frac,
        out_path=args.outpath,
        save_offline_data=save_offline_data,
        dataset=args.dataset,
        target_col=args.target,
        mu_model_type=args.mu_model_type,
        value_type_dast=args.value_type,
        value_type_dams=args.value_type,
        seed_sequence=args.seed_sequence if args.seed_sequence is not None else None,
        reuse_seeds_from=args.reuse_seeds_from,
        action_method=args.action_method,
        n_folds_dams=args.n_folds_dams,
        mu_hparams_json=mu_hparams_path,
        ope_mu_hparams=ope_mu_hparams,
        min_leaf_size=min_leaf_size,
        logistic_action_c=logistic_action_c,
        policytree_config=policytree_config,
        mst_config=mst_config,
        mst_action_method=args.mst_action_method,
        mst_split_loss=args.mst_split_loss,
        mu_crossfit_folds=args.mu_crossfit_folds,
        dams_inner_crossfit_folds=args.dams_inner_crossfit_folds,
        mst_n_folds_dams=args.mst_dams_folds,
        treatment_cost=args.treatment_cost,
        criteo_source=args.criteo_source,
        criteo_csv_path=args.criteo_csv_path,
        algo_jobs=args.algo_jobs,
        group_jobs=args.group_jobs,
        r_group_jobs=args.r_group_jobs,
        full_cohort=args.full_cohort,
        gmm_covariance_type=args.gmm_covariance_type,
        record_mu_timing=record_mu_timing,
    )


if __name__ == "__main__":
    main()
