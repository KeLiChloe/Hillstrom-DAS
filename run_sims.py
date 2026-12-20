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
  - evaluator 使用多 action 版 evaluate_policy_dual_dr
"""

import numpy as np
import pickle
import gzip
import os
import time
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from multiprocessing import get_context

from exp_io import write_run_params_json
from experiment_progress import simulation_progress
from das_variants import DAS_ACTIONS, das_methods
from outcome_model import tau_model_type_from_mu
from mu_hparams import (
    resolve_hparams,
    selected_value_type,
)


# ---------------------------------------------------------------------------
# gzip-transparent pickle helpers
# ---------------------------------------------------------------------------
def _pkl_dump(path: str, data) -> None:
    """Write data as gzip-compressed pickle (protocol 4)."""
    with gzip.open(path, "wb", compresslevel=6) as f:
        pickle.dump(data, f, protocol=4)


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
    load_criteo,
    load_hillstrom,
    prepare_pilot_impl,
    verify_impl_customer_alignment,
)

from estimation import LOGISTIC_MIN_PER_ARM_CLASS, estimate_segment_policy, cost_adjusted_argmax_rows
from evaluation import (  # 已改成多 action 版
    evaluate_policy_dual_dr,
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


from segmentation import (
    DEFAULT_M_CANDIDATES,
    run_kmeans_segmentation,
    run_kmeans_dams_segmentation,
    run_gmm_segmentation,
    run_gmm_dams_segmentation,
    run_dast_dams,
    run_clr_segmentation,
    run_clr_dams_segmentation,
    run_mst_dams,
)
from policytree import run_policytree_individual

POLICYTREE_DEPTH = 3
# None → exact policy_tree(depth). Default 2 with DEPTH=3 → hybrid_policy_tree.
POLICYTREE_SEARCH_DEPTH = 2

ALGO_LIST = ["dast", *CAUSAL_FOREST_VARIANTS, "mst", "clr", "kmeans", "gmm", "t_learner", "s_learner", "x_learner", "dr_learner", "uniform"]
# ALGO_LIST = ["kmeans", "kmeans_dams", "gmm", "gmm_dams", "clr", "clr_dams", "dast"]

eval_methods = ["dr", "dual_dr", "ipw", "dm"]

eval_classes = {
    "dr":      evaluate_policy_dr,
    "dual_dr": evaluate_policy_dual_dr,
    "ipw":     evaluate_policy_ipw,
    "dm":      evaluate_policy_dm,
}

M_candidates = DEFAULT_M_CANDIDATES

UNIFORM_BENCHMARKS = {
    "hillstrom": {"uniform_no_email": 0, "uniform_mens_email": 1, "uniform_womens_email": 2},
    "criteo": {"uniform_control": 0, "uniform_treatment": 1},
}


def _requires_leaf():
    return "mst" in ALGO_LIST or "dast" in ALGO_LIST or any(a in DAS_ACTIONS for a in ALGO_LIST)


META_LEARNERS = {"t_learner", "s_learner", "x_learner", "dr_learner"}


def _algorithm_groups(algorithms):
    shared_groups = (META_LEARNERS | {"uniform"}, CAUSAL_FOREST_VARIANTS.keys())
    groups = []
    for group in shared_groups:
        selected = [algo for algo in algorithms if algo in group]
        if selected:
            groups.append(selected)
    groups.extend([algo] for algo in algorithms if not any(algo in group for group in shared_groups))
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
):
    """Store gross OPE scalars (dm, dual_dr, ipw, dr)."""
    action = np.asarray(action_per_segment, dtype=int)
    for eval in eval_methods:
        value = eval_classes[eval](
            X_impl,
            D_impl,
            y_impl,
            seg_labels_impl,
            mu_models,
            action,
            propensities=None,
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
    simulation_progress(experiment_data)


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


def run_single_experiment(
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
    mu_crossfit_folds: int | None = None,
    treatment_cost: float = 0.0,
    criteo_source: str = "sklift",
    criteo_csv_path: str | None = None,
    algo_pool: ProcessPoolExecutor | None = None,
    group_progress=None,
    full_cohort: bool = False,
):
    if _requires_leaf():
        min_leaf_size = int(min_leaf_size)
    treatment_cost = float(treatment_cost)
    if treatment_cost > 0:
        print(f"[run_sims] treatment_cost={treatment_cost} (net action selection enabled)")
    # --------------------------------------------------
    # Load dataset based on parameter
    # --------------------------------------------------

    # 根据 dataset 参数选择加载函数
    dataset_loaders = {
        "hillstrom": load_hillstrom,
        "criteo": load_criteo,
    }
    
    if dataset not in dataset_loaders:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {list(dataset_loaders.keys())}")
    
    loader = dataset_loaders[dataset]
    loader_options = {"full_cohort": True} if full_cohort else {}
    if dataset == "criteo":
        loader_options = dict(criteo_source=criteo_source, criteo_csv_path=criteo_csv_path)
    X, y, D = loader(sample_frac=sample_frac, seed=seed, target_col=target_col, **loader_options)

    # --------------------------------------------------
    # 1–3. pilot + outcome models + Gamma_pilot (K-action DR)
    # --------------------------------------------------

    prep_out = prepare_pilot_impl(
        X,
        y,
        D,
        pilot_frac=pilot_frac,
        mu_model_type=mu_model_type,
        return_impl_customer_id=save_offline_data,
        mu_hparams=ope_mu_hparams,
        mu_crossfit_folds=mu_crossfit_folds,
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
        cohort_size = len(X)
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
        gamma_impl = None
        mu_impl = None

    inputs = dict(
        dataset=dataset, seed=seed, mu_model_type=mu_model_type, ope_mu_hparams=ope_mu_hparams,
        X_pilot=X_pilot, D_pilot=D_pilot, y_pilot=y_pilot, Gamma_pilot=Gamma_pilot,
        X_impl=X_impl, D_impl=D_impl, y_impl=y_impl, mu_pilot_models=mu_pilot_models,
        mu_pilot_oof=mu_pilot_oof, value_type_dast=value_type_dast, value_type_dams=value_type_dams,
        action_method=action_method, min_leaf_size=min_leaf_size, n_folds_dams=n_folds_dams,
        treatment_cost=treatment_cost,
        save_offline_data=save_offline_data,
    )
    if algo_pool is None:
        sim_result, impl_actions = _evaluate_algorithm_group(ALGO_LIST, **inputs)
    else:
        rng_state = np.random.get_state()
        groups = _algorithm_groups(ALGO_LIST)
        states = {tuple(group): "pending" for group in groups}
        if group_progress is not None:
            group_progress(states)
        futures = {
            algo_pool.submit(_evaluate_algorithm_group, group, rng_state=rng_state, **inputs): tuple(group)
            for group in groups
        }
        # Drain all groups before retrying a seed. Only publish full rounds to the PKL.
        for future in as_completed(futures):
            states[futures[future]] = "failed" if future.exception() is not None else "finished"
            if group_progress is not None:
                group_progress(states)
        sim_result, impl_actions = {"seed": int(seed)}, {}
        for future in futures:
            group_results, group_actions = future.result()
            sim_result.update(group_results)
            impl_actions.update(group_actions)

    # --------------------------------------------------
    # 输出 summary
    # --------------------------------------------------
    if save_offline_data:
        _attach_sim_implementation(
            sim_result,
            impl_actions,
            impl_customer_id=impl_customer_id,
            D_impl=D_impl,
            y_impl=y_impl,
            D_cohort=np.asarray(D, dtype=int),
            y_cohort=np.asarray(y, dtype=float),
            cohort_size=cohort_size,
            gamma_impl=gamma_impl,
            mu_impl=mu_impl,
        )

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


def _evaluate_algorithm_group(
    algorithms, *, dataset, seed, mu_model_type, ope_mu_hparams,
    X_pilot, D_pilot, y_pilot, Gamma_pilot, X_impl, D_impl, y_impl,
    mu_pilot_models, mu_pilot_oof, value_type_dast, value_type_dams,
    action_method, min_leaf_size, n_folds_dams, treatment_cost,
    save_offline_data, rng_state=None,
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
        _record_ope_scores(
            sim_result, algo, X_impl=X_impl, D_impl=D_impl, y_impl=y_impl,
            seg_labels_impl=np.arange(len(D_impl)), action_per_segment=actions,
            mu_models=mu_pilot_models,
        )
        sim_result[algo]["time"] = time.perf_counter() - t0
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
            mu_hparams=ope_mu_hparams,
        )

        mu_mat_impl_t = predict_mu_t_learner_matrix(
            t_models,
            X_impl,
        )

        a_hat_t = cost_adjusted_argmax_rows(
            mu_mat_impl_t, treatment_cost=treatment_cost,
        )
        seg_labels_impl_t = a_hat_t
        action_identity = np.arange(action_K, dtype=int)

        _record_ope_scores(
            sim_result,
            "t_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_t,
            action_per_segment=action_identity,
            mu_models=mu_pilot_models,
            
        )

        t1 = time.perf_counter()
        sim_result["t_learner"]["time"] = float(t1 - t0)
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
            mu_hparams=ope_mu_hparams,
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
        action_identity = np.arange(action_K, dtype=int)
        _record_ope_scores(
            sim_result,
            "s_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_s,
            action_per_segment=action_identity,
            mu_models=mu_pilot_models,
            
        )

        
        t1 = time.perf_counter()
        sim_result["s_learner"]["time"] = float(t1 - t0)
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

        # 3) evaluate with your existing multi-action dual DR evaluator
        # trick: treat each action as its own "segment id"
        seg_labels_impl_x = a_hat_x
        action_identity = np.arange(action_K, dtype=int)  # segment m -> action m

        _record_ope_scores(
            sim_result,
            "x_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_x,
            action_per_segment=action_identity,
            mu_models=mu_pilot_models,
            
        )
        
        t1 = time.perf_counter()
        sim_result["x_learner"]["time"] = float(t1 - t0)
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
                mu_hparams=ope_mu_hparams,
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
                mu_hparams=ope_mu_hparams,
            )

            # 2) predict individual best action on IMPLEMENTATION
            a_hat_dr, mu_hat_dr = dr_learner_policy_binary(dr_model, X_impl)

        a_hat_dr = cost_adjusted_argmax_rows(
            mu_hat_dr, treatment_cost=treatment_cost,
        )
            
        # 3) evaluate with your unified OPE interface
        seg_labels_impl_dr = a_hat_dr.astype(int)
        action_identity = np.arange(action_K, dtype=int)

        _record_ope_scores(
            sim_result,
            "dr_learner",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_dr,
            action_per_segment=action_identity,
            mu_models=mu_pilot_models,
            
        )

        t1 = time.perf_counter()
        sim_result["dr_learner"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(impl_actions, "dr_learner", seg_labels_impl_dr)

    for forest_key, tree_count in CAUSAL_FOREST_VARIANTS.items():
        if forest_key not in algorithms:
            continue
        print(f"{forest_key} started")
        t0 = time.perf_counter()
        cf_model = fit_multiarm_causal_forest(
            X_pilot,
            y_pilot,
            D_pilot,
            action_levels=np.arange(action_K),   # 确保列顺序与 0..K-1 对齐
            num_trees=tree_count,
            seed=int(seed),
        )
        a_hat_cf, mu_hat_cf = predict_best_action_multiarm(cf_model, X_impl)
        a_hat_cf = cost_adjusted_argmax_rows(
            mu_hat_cf, treatment_cost=treatment_cost,
        )
        seg_labels_impl_cf = a_hat_cf.astype(int)      # (n,)
        action_identity = np.arange(action_K, dtype=int)      # segment m -> action m
        _record_ope_scores(
            sim_result,
            forest_key,
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_cf,
            action_per_segment=action_identity,
            mu_models=mu_pilot_models,
            
        )
           
            
        t1 = time.perf_counter()
        sim_result[forest_key]["time"] = float(t1 - t0)
        sim_result[forest_key]["num_trees"] = tree_count
        if save_offline_data:
            _record_impl_action(impl_actions, forest_key, seg_labels_impl_cf)
        print(f"{forest_key} finished")

    # --------------------------------------------------
    # 4a. KMeans
    # --------------------------------------------------
    if "kmeans" in algorithms:
        t0 = time.perf_counter()
        kmeans_seg, seg_labels_pilot_kmeans, best_M_kmeans = run_kmeans_segmentation(
            X_pilot, M_candidates=M_candidates, random_state=seed
        )
        sim_result["kmeans"]["best_M"] = best_M_kmeans
        action_kmeans = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_kmeans,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )  # shape (M_k,), each in {0,...,K-1}
        seg_labels_impl_kmeans = kmeans_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "kmeans",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_kmeans,
            action_per_segment=action_kmeans,
            mu_models=mu_pilot_models,
            
        )
            
        t1 = time.perf_counter()
        sim_result["kmeans"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions, "kmeans", seg_labels_impl_kmeans, action_kmeans
            )
        print(
            f"KMeans - Segments: {len(np.unique(seg_labels_pilot_kmeans))}, "
            f"Actions: {action_kmeans}",
        )

    if "kmeans_dams" in algorithms:
        t0 = time.perf_counter()
        kmeans_dams_seg, seg_labels_pilot_kmeans_dams, best_M_kmeans_dams = (
            run_kmeans_dams_segmentation(
                X_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                M_candidates=M_candidates,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                treatment_cost=treatment_cost,
            )
        )
        sim_result["kmeans_dams"]["best_M"] = best_M_kmeans_dams
        
        action_kmeans_dams = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_kmeans_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_kmeans_dams = kmeans_dams_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "kmeans_dams",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_kmeans_dams,
            action_per_segment=action_kmeans_dams,
            mu_models=mu_pilot_models,
            
        )
        
        t1 = time.perf_counter()
        sim_result["kmeans_dams"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "kmeans_dams",
                seg_labels_impl_kmeans_dams,
                action_kmeans_dams,
            )
        print(
            f"KMeans_DAMS - Segments: {len(np.unique(seg_labels_pilot_kmeans_dams))}, "
            f"Actions: {action_kmeans_dams}",
        )

    # --------------------------------------------------
    # 4b. GMM
    # --------------------------------------------------
    if "gmm" in algorithms:
        t0 = time.perf_counter()
        gmm_seg, seg_labels_pilot_gmm, best_M_gmm = run_gmm_segmentation(
            X_pilot,
            M_candidates=M_candidates,
            random_state=seed,
        )
        sim_result["gmm"]["best_M"] = best_M_gmm
        
        action_gmm = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_gmm,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_gmm = gmm_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "gmm",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_gmm,
            action_per_segment=action_gmm,
            mu_models=mu_pilot_models,
            
        )
            
        t1 = time.perf_counter()
        sim_result["gmm"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions, "gmm", seg_labels_impl_gmm, action_gmm
            )
        print(
            f"GMM - Segments: {len(np.unique(seg_labels_pilot_gmm))}, "
            f"Actions: {action_gmm}",
        )

    if "gmm_dams" in algorithms:
        t0 = time.perf_counter()
        gmm_dams_seg, seg_labels_pilot_gmm_dams, best_M_gmm_dams = (
            run_gmm_dams_segmentation(
                X_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                M_candidates,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                treatment_cost=treatment_cost,
            )
        )
        
        sim_result["gmm_dams"]["best_M"] = best_M_gmm_dams
        
        action_gmm_dams = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_gmm_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_gmm_dams = gmm_dams_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "gmm_dams",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_gmm_dams,
            action_per_segment=action_gmm_dams,
            mu_models=mu_pilot_models,
            
        )
            
        t1 = time.perf_counter()
        sim_result["gmm_dams"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "gmm_dams",
                seg_labels_impl_gmm_dams,
                action_gmm_dams,
            )
        print(
            f"GMM_DAMS - Segments: {len(np.unique(seg_labels_pilot_gmm_dams))}, "
            f"Actions: {action_gmm_dams}",
        )

    # --------------------------------------------------
    # 4c. CLR
    # --------------------------------------------------
    if "clr" in algorithms:
        t0 = time.perf_counter()
        clr_seg, seg_labels_pilot_clr, best_M_clr = run_clr_segmentation(
            X_pilot,
            D_pilot,
            y_pilot,
            M_candidates,
            random_state=seed,
        )
        sim_result["clr"]["best_M"] = best_M_clr
        
        action_clr = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_clr,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_clr = clr_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "clr",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_clr,
            action_per_segment=action_clr,
            mu_models=mu_pilot_models,
            
        )
            
        t1 = time.perf_counter()
        sim_result["clr"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions, "clr", seg_labels_impl_clr, action_clr
            )
        print(
            f"CLR - Segments: {len(np.unique(seg_labels_pilot_clr))}, "
            f"Actions: {action_clr}",
        )

    if "clr_dams" in algorithms:
        t0 = time.perf_counter()
        clr_dams_seg, seg_labels_pilot_clr_dams, best_M_clr_dams = (
            run_clr_dams_segmentation(
                X_pilot,
                D_pilot,
                y_pilot,
                Gamma_pilot,
                M_candidates,
                random_state=seed,
                value_type_dams=value_type_dams,
                action_method=action_method,
                n_folds=n_folds_dams,
                treatment_cost=treatment_cost,
            )
        )
        sim_result["clr_dams"]["best_M"] = best_M_clr_dams
        action_clr_dams = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_clr_dams,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        seg_labels_impl_clr_dams = clr_dams_seg.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "clr_dams",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_clr_dams,
            action_per_segment=action_clr_dams,
            mu_models=mu_pilot_models,
            
        )
        t1 = time.perf_counter()
        sim_result["clr_dams"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                "clr_dams",
                seg_labels_impl_clr_dams,
                action_clr_dams,
            )
        print(
            f"CLR_DAMS - Segments: {len(np.unique(seg_labels_pilot_clr_dams))}, "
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
            X_pilot,
            D_pilot,
            y_pilot,
            Gamma_pilot,
            M_candidates,
            min_leaf_size=min_leaf_size,
            value_type_dast=value_type_dast,
            value_type_dams=value_type_dams,
            action_method=method,
            n_folds=n_folds_dams,
            treatment_cost=treatment_cost,
        )
        
        sim_result[das_key]["best_M"] = best_M_dast

        seg_labels_impl_dast = tree_final.assign(X_impl)
        _record_ope_scores(
            sim_result,
            das_key,
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_dast,
            action_per_segment=best_action_dast_pilot,
            mu_models=mu_pilot_models,
            
        )
            
        t1 = time.perf_counter()
        sim_result[das_key]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions,
                das_key,
                seg_labels_impl_dast,
                best_action_dast_pilot,
            )
        print(
            f"{das_key} - Segments: {len(np.unique(seg_labels_pilot_dast))}, "
            f"Actions: {best_action_dast_pilot}",
        )

    # MST
    if "mst" in algorithms:
        t0 = time.perf_counter()
        tree_mst, seg_labels_pilot_mst, best_M_mst = run_mst_dams(
            X_pilot,
            D_pilot,
            y_pilot,
            Gamma_pilot,
            M_candidates,
            min_leaf_size=min_leaf_size,
            value_type_dams=value_type_dams,
            action_method=action_method,
            n_folds=n_folds_dams,
            treatment_cost=treatment_cost,
        )
        action_mst = estimate_segment_policy(
            X_pilot, y_pilot, D_pilot, seg_labels_pilot_mst,
            method=action_method, Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
        )
        sim_result["mst"]["best_M"] = best_M_mst

        print(
            f"MST - Segments: {len(np.unique(seg_labels_pilot_mst))}, "
            f"Actions: {action_mst}",
        )

        seg_labels_impl_mst = tree_mst.assign(X_impl)
        _record_ope_scores(
            sim_result,
            "mst",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_impl_mst,
            action_per_segment=action_mst,
            mu_models=mu_pilot_models,
            
        )
        
        t1 = time.perf_counter()
        sim_result["mst"]["time"] = float(t1 - t0)
        if save_offline_data:
            _record_impl_action(
                impl_actions, "mst", seg_labels_impl_mst, action_mst
            )

        # ---- Causal Forest benchmark (grf multi_arm_causal_forest) ----
    

    # Policytree (R based) — individual policy: fit on pilot, predict per customer
    if "policytree" in algorithms:
        t0 = time.perf_counter()
        action_impl_policytree = run_policytree_individual(
            X_pilot, y_pilot, D_pilot,
            X_impl,
            depth=POLICYTREE_DEPTH,
            treatment_cost=treatment_cost,
            search_depth=POLICYTREE_SEARCH_DEPTH,
            seed=int(seed),
        )

        sim_result["policytree"]["depth"] = POLICYTREE_DEPTH
        sim_result["policytree"]["search_depth"] = POLICYTREE_SEARCH_DEPTH

        # Treat each impl customer as their own "segment" for OPE reuse
        seg_labels_individual = np.arange(len(X_impl))
        _record_ope_scores(
            sim_result,
            "policytree",
            X_impl=X_impl,
            D_impl=D_impl,
            y_impl=y_impl,
            seg_labels_impl=seg_labels_individual,
            action_per_segment=action_impl_policytree,
            mu_models=mu_pilot_models,
            
        )

        t1 = time.perf_counter()
        sim_result["policytree"]["time"] = float(t1 - t0)

        if save_offline_data:
            _record_impl_action(impl_actions, "policytree", action_impl_policytree)

        n_treated = int((action_impl_policytree > 0).sum())
        mode = (
            f"hybrid(search.depth={POLICYTREE_SEARCH_DEPTH})"
            if POLICYTREE_SEARCH_DEPTH is not None
            else "exact"
        )
        print(
            f"PolicyTree (depth={POLICYTREE_DEPTH}, {mode}) - "
            f"Treated: {n_treated}/{len(action_impl_policytree)}, "
            f"Time: {t1 - t0:.2f} seconds"
        )

    return sim_result, impl_actions


def _param_equal(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            pass
    return a == b


def _load_experiment_checkpoint(out_path: str, expected_params: dict) -> tuple[dict, bool]:
    """
    Load an existing checkpoint or return a fresh experiment_data dict.
    Returns (experiment_data, already_complete).
    """
    # Pre-CLI checkpoints omitted these keys; treat missing as historical hardcodes.
    _legacy_fold_defaults = {
        "n_folds_dams": 5,
        "treatment_cost": 0.0,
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
    mismatches = []
    for key, expected in expected_params.items():
        if key in {"seeds", "attempts_used"}:
            continue
        if key == "criteo_source" and key not in saved:
            saved_val = "sklift"
        elif key not in saved and key in _legacy_fold_defaults:
            saved_val = _legacy_fold_defaults[key]
        else:
            saved_val = saved.get(key)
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
    if n_done >= n_sim:
        print(f"Checkpoint already complete ({n_done}/{n_sim}): {out_path}")
        return experiment_data, True

    attempts = int(saved.get("attempts_used", 0))
    print(
        f"Resuming checkpoint ({n_done}/{n_sim} results, "
        f"{attempts} attempts used): {out_path}"
    )
    return experiment_data, False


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
    mu_crossfit_folds: int | None = None,
    treatment_cost: float = 0.0,
    reuse_seeds: list[int] | None = None,
    reuse_seeds_from: str | None = None,
    criteo_source: str = "sklift",
    criteo_csv_path: str | None = None,
    algo_pool: ProcessPoolExecutor | None = None,
    full_cohort: bool = False,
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
        print(f"Reusing {len(fixed_seeds)} successful seeds from {reuse_seeds_from}")

    expected_params = {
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
    expected_params["algorithm_groups"] = _algorithm_groups(ALGO_LIST) if algo_pool is not None else None
    if any(key in DAS_ACTIONS for key in ALGO_LIST):
        expected_params["dast_action_methods"] = das_methods(ALGO_LIST, action_method)
    if "mst" in ALGO_LIST:
        expected_params["mst_grow_protocol"] = "deterministic_depth_reuse"
    if ("logistic" in das_methods(ALGO_LIST, action_method).values()
            or (action_method == "logistic" and set(ALGO_LIST) & {
                "mst", "kmeans", "kmeans_dams", "gmm", "gmm_dams", "clr", "clr_dams"
            })):
        expected_params["logistic_min_per_arm_class"] = LOGISTIC_MIN_PER_ARM_CLASS
    if _requires_leaf():
        expected_params["min_leaf_size"] = min_leaf_size
    if dataset == "criteo":
        expected_params["criteo_source"] = criteo_source
        if criteo_source == "local":
            expected_params["criteo_csv_path"] = criteo_csv_path
    experiment_data, already_complete = _load_experiment_checkpoint(
        out_path, expected_params
    )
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
        for _ in range(attempts_used):
            seed_rng.randint(0, 1_000_000)
    def report_groups(states):
        simulation_progress(experiment_data, group_states=states)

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
            res = run_single_experiment(
                sample_frac=sample_frac,
                pilot_frac=pilot_frac,
                train_frac=train_frac,
                dataset=dataset,
                target_col=target_col,
                mu_model_type=mu_model_type,
                value_type_dast=value_type_dast,
                value_type_dams=value_type_dams,
                seed=int(seed),
                save_offline_data=save_offline_data,
                action_method=action_method,
                n_folds_dams=n_folds_dams,
                ope_mu_hparams=ope_mu_hparams,
                min_leaf_size=min_leaf_size,
                mu_crossfit_folds=mu_crossfit_folds,
                treatment_cost=treatment_cost,
                criteo_source=criteo_source,
                criteo_csv_path=criteo_csv_path,
                algo_pool=algo_pool,
                group_progress=report_groups,
                full_cohort=full_cohort,
            )
        except BrokenProcessPool:
            raise
        except Exception as exc:
            import traceback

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
        print(f'[SIM {len(experiment_data["results"])}/{N_sim}] saved → {out_path}')
        print("-" * 60)

    print("\nALL SIMULATIONS DONE.")
    print(f"Results saved in '{out_path}'")
    if stz_path:
        print(f"STZ sidecar saved in '{stz_path}'")


def main(*, save_offline_data: bool = True):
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
        choices=["hillstrom", "criteo"],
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
        help="Action method for legacy dast and segment baselines. Named DAS variants use their own methods.",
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

    parser.add_argument(
        "--algo-jobs", type=int, default=1,
        help="Parallel groups per seed. The forest variants share one group, and meta-learners share another with uniform.",
    )
    parser.add_argument(
        "--algo_list",
        nargs="+",
        default=None,
        help=(
            "Algorithms to run (space-separated). "
            "Default: module ALGO_LIST. Example: "
            "--algo_list dast-logistic-action dast-dim-action dast-dr-action mst uniform. 'uniform' adds the dataset's benchmark policies."
        ),
    )

    parser.add_argument(
        "--mu_hparams_json",
        type=str,
        default=None,
        help=(
            "Optional override path to hparams JSON. If omitted, requires "
            "hparams_separate/{dataset}/{target}.json (finetune_mu + finetune_dast)."
        ),
    )

    parser.add_argument("--criteo_source", choices=["sklift", "local"], default="sklift",
                        help="Criteo: original 10%% data through sklift or a local CSV")
    parser.add_argument("--criteo_csv_path", default=None, help="Existing Criteo 10%% CSV(.gz) for local mode")

    args = parser.parse_args()

    if args.full_cohort and (args.dataset != "hillstrom" or args.sample_frac != 1.0):
        parser.error("--full-cohort requires --dataset hillstrom --sample_frac 1")
    if args.treatment_cost < 0:
        parser.error("--treatment_cost must be >= 0")
    if args.mu_crossfit_folds is not None and args.mu_crossfit_folds < 2:
        parser.error("--mu-crossfit-folds must be >= 2")

    if args.algo_jobs < 1:
        parser.error("--algo-jobs must be a positive integer")

    if args.algo_list is not None:
        for name in args.algo_list:
            if name.startswith("causal_forest") and name not in CAUSAL_FOREST_VARIANTS:
                parser.error("Choose causal_forest_100 or causal_forest_1000.")
            if name.startswith("dast-") and name not in DAS_ACTIONS:
                parser.error(f"Unknown DAS variant {name!r}. Choose from {list(DAS_ACTIONS)}")
        ALGO_LIST[:] = list(dict.fromkeys(args.algo_list))
        print(f"Using --algo_list: {ALGO_LIST}")

    pilot_frac = args.pilot_frac  # fraction of data for pilot
    train_frac = 0.7  # 70% pilot for training
    
    if args.seed_sequence is not None and args.reuse_seeds_from is None:
        print(f"Using fixed sequence seed: {args.seed_sequence}")

    if args.value_type == "auto":
        args.value_type = selected_value_type(
            args.dataset, args.target, args.mu_model_type, args.treatment_cost, args.mu_hparams_json
        )
    print(f"  value_type: {args.value_type}")
    mu_hparams_path, ope_mu_hparams, _, min_leaf_size = resolve_hparams(
        dataset=args.dataset,
        target=args.target,
        mu_model_type=args.mu_model_type,
        meta_learner_mu_model_type=args.mu_model_type,
        value_type_dast=args.value_type,
        value_type_dams=args.value_type,
        explicit_path=args.mu_hparams_json,
        require_leaf=_requires_leaf(),
        treatment_cost=args.treatment_cost,
    )
    print(f"Loaded permanent hparams from {mu_hparams_path}")
    print(f"  shared outcome model ({args.mu_model_type}): {ope_mu_hparams}")
    if min_leaf_size is not None:
        print(f"  min_leaf_size: {min_leaf_size}")
    worker_count = min(args.algo_jobs, len(_algorithm_groups(ALGO_LIST)))
    # Spawn fresh processes for R and native ML libraries.
    executor = (
        ProcessPoolExecutor(max_workers=worker_count, mp_context=get_context("spawn"))
        if worker_count > 1 else nullcontext()
    )
    with executor as pool:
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
            mu_crossfit_folds=args.mu_crossfit_folds,
            treatment_cost=args.treatment_cost,
            criteo_source=args.criteo_source,
            criteo_csv_path=args.criteo_csv_path,
            algo_pool=pool,
            full_cohort=args.full_cohort,
        )


if __name__ == "__main__":
    main()
