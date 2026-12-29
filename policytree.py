# policytree.py
"""
Policy Tree individual-level policy recommendations via R's policytree package.

Workflow:
1. Fit GRF multi_arm_causal_forest on pilot data (W always as factor)
2. Compute doubly-robust scores (Gamma)
3. When treatment_cost > 0, subtract c from non-reference Gamma columns (net)
4. Fit a shallow policy tree on (X, Gamma)
   - default: hybrid_policy_tree(depth=3, search.depth=2)
   - exact: policy_tree(depth=k) when search_depth is None
5. Predict recommended action per implementation customer (type="action.id")

NOTE: we do NOT use a numpy2ri localconverter block.  The numpy2ri converter
round-trips rpy2 R objects back through numpy, stripping class attributes and
turning R numeric vectors into R 'array' objects.  Instead every R object is
built explicitly from rpy2 primitive constructors so GRF sees the correct types:
  X → R matrix   (class: 'matrix' 'array')
  Y → R numeric  (class: 'numeric')
  W → R factor   (class: 'factor')
"""

from __future__ import annotations

import numpy as np

from estimation import gamma_with_action_cost

DEFAULT_POLICYTREE_CONFIG = {
    "depth": 3,
    "search_depth": 2,
    "split_step": 1,
    "min_node_size": 1,
}

_r_initialized = False
_ro = None
_grf = None
_policytree_r = None


def _init_r():
    global _r_initialized, _ro, _grf, _policytree_r
    if _r_initialized:
        return
    import rpy2.robjects as ro
    from rpy2.robjects.packages import importr
    _ro = ro
    _grf = importr("grf")
    _policytree_r = importr("policytree")
    _r_initialized = True
    print("[policytree] R packages loaded (grf, policytree)", flush=True)


# =====================================================================
#  Explicit R object constructors (no localconverter / numpy2ri)
# =====================================================================

def _as_r_matrix(arr2d: np.ndarray):
    """(n, p) float64 numpy array → R matrix (class 'matrix' 'array')."""
    n, p = arr2d.shape
    flat = arr2d.reshape(-1).tolist()
    rvec = _ro.FloatVector(flat)
    return _ro.r.matrix(rvec, nrow=n, ncol=p, byrow=True)


def _as_r_numeric(arr1d: np.ndarray):
    """1-D float64 numpy array → R numeric vector (class 'numeric')."""
    return _ro.FloatVector(arr1d.tolist())


def _as_r_factor(arr1d_int: np.ndarray):
    """1-D int numpy array → R factor (class 'factor')."""
    ivec = _ro.IntVector(arr1d_int.tolist())
    return _ro.r["as.factor"](ivec)


def _gamma_column_actions(gamma_r) -> np.ndarray:
    """
    Return the actual action label for each column of the Gamma matrix,
    in R column order.

    policytree predict(type='action.id') returns 1-based column indices;
    this mapping converts those back to the original integer treatment codes.
    """
    n_cols = int(list(_ro.r("ncol")(gamma_r))[0])
    if n_cols < 1:
        raise ValueError("Gamma matrix has no columns")

    colnames = _ro.r("colnames")(gamma_r)
    if list(_ro.r["is.null"](colnames))[0]:
        # fallback: assume columns are 0, 1, ..., n_cols-1
        return np.arange(n_cols, dtype=int)

    return np.array([int(float(str(s))) for s in list(colnames)], dtype=int)


def _gamma_r_to_numpy(gamma_r) -> np.ndarray:
    """R Gamma matrix → (n, K) float64 numpy array."""
    return np.array(_ro.r["as.matrix"](gamma_r), dtype=np.float64)


def _as_r_gamma_matrix(gamma: np.ndarray, action_identity: np.ndarray):
    """(n, K) numpy array → R matrix with action colnames."""
    rmat = _as_r_matrix(np.asarray(gamma, dtype=np.float64))
    names = _ro.StrVector([str(int(a)) for a in action_identity])
    # Must use colnames<- ; colnames(x, value) does not assign.
    return _ro.r("`colnames<-`")(rmat, names)


def _net_gamma_matrix(
    gamma: np.ndarray,
    action_identity: np.ndarray,
    treatment_cost: float,
    reference_action: int,
) -> np.ndarray:
    """Subtract per-treatment cost from non-reference Gamma columns."""
    c = float(treatment_cost)
    if c <= 0:
        return gamma
    out = gamma.copy()
    ref = int(reference_action)
    for j, a in enumerate(action_identity):
        out[:, j] = gamma_with_action_cost(
            gamma[:, j], int(a), c, reference_action=ref
        )
    return out


def _fit_policy_tree(
    X_r,
    gamma_r,
    *,
    depth: int,
    search_depth: int | None,
    split_step: int,
    min_node_size: int,
):
    """Exact policy_tree, or hybrid_policy_tree when search_depth is set."""
    depth = int(depth)
    split_step = int(split_step)
    min_node_size = int(min_node_size)

    if search_depth is None:
        print(f"[policytree] fitting policy_tree(depth={depth}) ...", flush=True)
        return _policytree_r.policy_tree(
            X_r,
            gamma_r,
            depth=depth,
            split_step=split_step,
            min_node_size=min_node_size,
        )

    search_depth = int(search_depth)
    if search_depth < 1:
        raise ValueError(f"search_depth must be >= 1, got {search_depth}")
    if depth <= search_depth:
        raise ValueError(
            f"hybrid needs depth > search_depth; got depth={depth}, "
            f"search_depth={search_depth}"
        )
    print(
        f"[policytree] fitting hybrid_policy_tree("
        f"depth={depth}, search.depth={search_depth}) ...",
        flush=True,
    )
    return _policytree_r.hybrid_policy_tree(
        X_r,
        gamma_r,
        depth=depth,
        search_depth=search_depth,
        split_step=split_step,
        min_node_size=min_node_size,
    )


# =====================================================================
#  Public API: individual policy (classic policytree usage)
# =====================================================================

def run_policytree_individual(
    X_pilot: np.ndarray,
    y_pilot: np.ndarray,
    D_pilot: np.ndarray,
    X_impl: np.ndarray,
    depth: int = 3,
    treatment_cost: float = 0.0,
    reference_action: int | None = None,
    *,
    search_depth: int | None = 2,
    split_step: int = 1,
    min_node_size: int = 1,
    seed: int | None = None,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """
    Classic policytree usage: fit on pilot, predict individual actions for
    implementation customers.

    Steps:
      1. Fit GRF multi_arm_causal_forest on pilot (W as R factor).
      2. Compute double_robust_scores → Gamma (N_pilot × K).
      3. When treatment_cost > 0, use net Gamma (subtract c on non-ref arms).
      4. Fit tree on (X_pilot, Gamma):
         - search_depth is None → exact policy_tree(depth)
         - else → hybrid_policy_tree(depth, search.depth=search_depth)
      5. Predict per-customer action for each row of X_impl.

    Parameters
    ----------
    X_pilot : (N_pilot, d)
    y_pilot : (N_pilot,)
    D_pilot : (N_pilot,)  integer-coded treatments
    X_impl  : (N_impl, d)
    depth   : int
        Tree depth (default 3). Exact search uses this directly; hybrid builds
        a tree of this depth by looking ahead ``search_depth`` splits.
    treatment_cost : float
        Per-unit cost on non-reference actions (default 0 = gross Gamma).
    reference_action : int or None
        Reference arm with no cost (default: min unique action in pilot).
    search_depth : int or None
        If None, exact ``policy_tree``. Default 2 with depth=3 uses official
        ``hybrid_policy_tree(depth=3, search.depth=2)``.
    split_step : int
        policytree approximation: consider every ``split_step``-th candidate
        split (default 1 = all splits).
    min_node_size : int
        Smallest permitted terminal node size (default 1).
    seed : int or None
        Passed to grf::multi_arm_causal_forest for reproducibility.

    diagnostics : dict or None
        Optional output for the structural leaf count.

    Returns
    -------
    action_impl : np.ndarray, shape (N_impl,)
        Per-customer recommended action, using the original treatment codes.
    """
    prepared = prepare_policytree(
        X_pilot, y_pilot, D_pilot, X_impl, treatment_cost=treatment_cost,
        reference_action=reference_action, seed=seed,
    )
    return predict_prepared_policytree(
        prepared, depth=depth, search_depth=search_depth,
        split_step=split_step, min_node_size=min_node_size, diagnostics=diagnostics,
    )


def _validation_grf_scores(forest, outcome_forest, propensity_forest, X_val_r,
                           levels, D_val, y_val, *, num_threads, binary_outcome):
    """Use training-fold forests to build held-out multi-arm AIPW scores."""
    predict = _ro.r["predict"]
    y_val = np.asarray(y_val, dtype=float).ravel()
    D_val = np.asarray(D_val, dtype=int).ravel()
    n_val = len(y_val)
    if len(D_val) != n_val or X_val_r.nrow != n_val or not np.isin(D_val, levels).all():
        raise ValueError("Invalid Policy Tree validation outcomes or action labels.")

    tau = np.asarray(predict(forest, X_val_r, **{"num.threads": num_threads}).rx2("predictions"))
    tau = tau.reshape(n_val, len(levels) - 1)
    marginal_y = np.asarray(
        predict(outcome_forest, X_val_r, **{"num.threads": num_threads}).rx2("predictions")
    ).reshape(n_val)
    propensity_r = predict(propensity_forest, X_val_r, **{"num.threads": num_threads}).rx2("predictions")
    propensity_levels = _gamma_column_actions(propensity_r)
    if set(propensity_levels) != set(levels):
        raise ValueError("GRF propensity columns do not match the treatment levels.")
    order = [int(np.flatnonzero(propensity_levels == action)[0]) for action in levels]
    propensity = np.asarray(propensity_r, dtype=float)[:, order]

    # Reconstruct the action-specific means from the marginal mean and contrasts.
    baseline = marginal_y - np.sum(propensity[:, 1:] * tau, axis=1)
    mu = np.column_stack((baseline, baseline[:, None] + tau))
    if binary_outcome:
        mu = np.clip(mu, 0.0, 1.0)
    rows = np.arange(n_val)
    observed = np.searchsorted(levels, D_val)
    observed_propensity = propensity[rows, observed]
    if not np.isfinite(mu).all() or not np.isfinite(propensity).all() or np.any(observed_propensity <= 0):
        raise ValueError("Nonfinite GRF predictions or zero propensity for a validation action.")
    gamma = mu.copy()
    gamma[rows, observed] += (y_val - mu[rows, observed]) / observed_propensity
    return gamma


def prepare_policytree(X_pilot, y_pilot, D_pilot, X_impl, *,
                       treatment_cost=0.0, reference_action=None, seed=None,
                       validation_outcomes=None, binary_outcome=False):
    """Fit the training forest once; optionally return held-out AIPW scores too."""
    _init_r()

    # ── normalise inputs ──────────────────────────────────────────────────────
    X_pilot = np.asarray(X_pilot, dtype=np.float64)
    y_pilot = np.asarray(y_pilot, dtype=np.float64).ravel()
    D_pilot = np.asarray(D_pilot).ravel().astype(int)
    X_impl = np.asarray(X_impl, dtype=np.float64)
    if X_pilot.ndim == 1:
        X_pilot = X_pilot.reshape(-1, 1)
    if X_impl.ndim == 1:
        X_impl = X_impl.reshape(-1, 1)

    unique_actions = np.unique(D_pilot)
    if len(unique_actions) < 2:
        raise ValueError(
            f"policytree needs >= 2 actions in pilot data, got {unique_actions}"
        )
    ref = int(np.min(unique_actions) if reference_action is None else reference_action)
    c = float(treatment_cost)

    n_train, n_impl = X_pilot.shape[0], X_impl.shape[0]
    print(
        f"[policytree] start: n_train={n_train}, n_impl={n_impl}, "
        f"d={X_pilot.shape[1]}, "
        f"actions={unique_actions.tolist()}, treatment_cost={c}, ref={ref}",
        flush=True,
    )

    # ── build R objects (no localconverter) ───────────────────────────────────
    X_r = _as_r_matrix(X_pilot)
    y_r = _as_r_numeric(y_pilot)
    D_r = _as_r_factor(D_pilot)
    X_impl_r = _as_r_matrix(X_impl)

    # ── GRF forest → Gamma ────────────────────────────────────────────────────
    print("[policytree] fitting multi_arm_causal_forest ...", flush=True)
    from causal_forest import GRF_NUM_THREADS

    forest_args = {"num_threads": GRF_NUM_THREADS}
    if seed is not None:
        forest_args["seed"] = int(seed)
    if validation_outcomes is not None:
        # Keep the nuisance forests GRF normally fits internally so we can
        # predict on validation rows. Feed their OOB predictions to the causal forest.
        pred = _ro.r["predict"]
        nuisance_args = dict(forest_args, num_trees=500)
        outcome_forest = _grf.multi_regression_forest(X_r, _ro.r["as.matrix"](y_r), **nuisance_args)
        propensity_forest = _grf.probability_forest(X_r, D_r, ci_group_size=1, **nuisance_args)
        forest_args["Y_hat"] = pred(outcome_forest).rx2("predictions")
        forest_args["W_hat"] = pred(propensity_forest).rx2("predictions")

    # Policytree computes scores using the forest's cached OOB predictions.
    forest = _grf.multi_arm_causal_forest(X_r, y_r, D_r, **forest_args)

    print("[policytree] computing double_robust_scores (Gamma) ...", flush=True)
    gamma_r = _policytree_r.double_robust_scores(forest)
    action_identity = _gamma_column_actions(gamma_r)  # actual action labels per column
    if c > 0:
        gamma_np = _net_gamma_matrix(_gamma_r_to_numpy(gamma_r), action_identity, c, ref)
        gamma_r = _as_r_gamma_matrix(gamma_np, action_identity)
        # Confirm colnames stuck (guards the old colnames(x, value) bug).
        mapped = _gamma_column_actions(gamma_r)
        if not np.array_equal(mapped, action_identity):
            raise RuntimeError(
                f"net Gamma colnames mismatch: got {mapped.tolist()}, "
                f"expected {action_identity.tolist()}"
            )
        print(
            f"[policytree] net Gamma: subtract c={c} on arms != {ref}",
            flush=True,
        )
    print(
        f"[policytree] Gamma: {n_train} x {len(action_identity)}, "
        f"column actions = {action_identity.tolist()}",
        flush=True,
    )

    prepared = (X_r, X_impl_r, gamma_r, action_identity)
    if validation_outcomes is None:
        return prepared
    D_val, y_val = validation_outcomes
    return prepared, _validation_grf_scores(
        forest, outcome_forest, propensity_forest, X_impl_r,
        unique_actions, D_val, y_val, num_threads=GRF_NUM_THREADS, binary_outcome=binary_outcome,
    )


def predict_prepared_policytree(prepared, *, depth, search_depth, split_step, min_node_size,
                                diagnostics=None):
    """Fit one policy tree using the prepared training scores and predict actions."""
    X_r, X_impl_r, gamma_r, action_identity = prepared
    # ── policy tree ───────────────────────────────────────────────────────────
    tree = _fit_policy_tree(
        X_r,
        gamma_r,
        depth=depth,
        search_depth=search_depth,
        split_step=split_step,
        min_node_size=min_node_size,
    )

    if diagnostics is not None:
        diagnostics["n_leaves"] = sum(
            bool(node.rx2("is_leaf")[0]) for node in tree.rx2("nodes")
        )

    # ── predict on implementation set ─────────────────────────────────────────
    print("[policytree] predicting on implementation set ...", flush=True)
    action_r = _policytree_r.predict_policy_tree(tree, X_impl_r, type="action.id")
    action_ids_raw = np.array(list(action_r), dtype=int)  # 1-based column index

    # Convert 1-based column index → 0-based → actual action label
    recommended_idx = action_ids_raw - 1
    n_cols = len(action_identity)
    if recommended_idx.min() < 0 or recommended_idx.max() >= n_cols:
        raise ValueError(
            f"R action.id out of range [1, {n_cols}]; "
            f"got [{action_ids_raw.min()}, {action_ids_raw.max()}]"
        )

    action_impl = action_identity[recommended_idx]

    unique_rec, counts = np.unique(action_impl, return_counts=True)
    dist = ", ".join(f"a={a}:{c}" for a, c in zip(unique_rec, counts))
    print(f"[policytree] done: recommended actions {{{dist}}}", flush=True)

    return action_impl.astype(int)
