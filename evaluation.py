import numpy as np


# =========================================================
# 工具函数：处理动作空间 & propensity
# =========================================================

def _infer_actions(D_impl, mu_models):
    """
    根据 D_impl 和 mu_models 推断动作空间 {0,1,...,K-1} 和 K。
    要求动作已经编码为非负整数。
    """
    D_impl = np.asarray(D_impl).astype(int)
    # 所有在数据里出现过的动作
    actions_data = np.unique(D_impl)
    # 所有有模型的动作
    actions_model = np.array(sorted(mu_models.keys()), dtype=int)

    actions = np.unique(np.concatenate([actions_data, actions_model]))
    if actions.min() < 0:
        raise ValueError("Actions must be encoded as non-negative integers (0,1,2,...)")

    K = int(actions.max()) + 1
    return actions, K


def _get_propensity_per_action(D_impl, actions, propensities):
    """
    返回每个动作 a 的行为策略概率 e_a.

    参数
    ----
    D_impl : array-like (n,)
        实际被行为策略选择的动作（日志中的 D）
    actions : array of int
        所有动作标签（例如 [0,1,2]）
    propensities : None, dict 或 1D array
        - None: 用 D_impl 的经验分布 P(D=a)
        - dict: {a: e_a}
        - array-like: e[a] = 对应动作 a 的概率

    返回
    ----
    e : np.ndarray, shape (K,)
        第 a 个元素为 e_a
    """
    D_impl = np.asarray(D_impl).astype(int)
    max_a = int(actions.max())
    K = max_a + 1
    e = np.zeros(K, dtype=float)

    if propensities is None:
        # 用经验分布 P(D=a)
        n = len(D_impl)
        for a in actions:
            e[a] = (D_impl == a).mean()
    elif isinstance(propensities, dict):
        for a in actions:
            e[a] = float(propensities.get(a, 0.0))
    else:
        # 当作 1D array 处理: e[a] = propensities[a]
        prop_arr = np.asarray(propensities, dtype=float)
        if prop_arr.ndim != 1 or prop_arr.shape[0] < K:
            raise ValueError("propensities as array must have length >= max(actions)+1")
        e[:] = prop_arr[:K]

    # 避免除0
    e = np.clip(e, 1e-6, 1.0)
    return e


def _build_mu_matrix(mu_models, X_impl, K):
    from outcome_model import predict_mu_values

    n = X_impl.shape[0]
    mu_mat = np.zeros((n, K), dtype=float)

    for a, model in mu_models.items():
        a_int = int(a)
        mu_mat[:, a_int] = predict_mu_values(model, X_impl)

    return mu_mat


def compute_dr_gamma_matrix(
    X_impl,
    D_impl,
    y_impl,
    mu_models,
    propensities=None,
):
    """
    DR pseudo-outcome matrix on the implementation set.

    Gamma_{i,a} = mu_a(x_i) + 1{D_i = a} / e_a * (y_i - mu_a(x_i))

    Returns
    -------
    Gamma : np.ndarray, shape (n, K)
    """
    X_impl = np.asarray(X_impl)
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)

    actions, K = _infer_actions(D_impl, mu_models)
    e = _get_propensity_per_action(D_impl, actions, propensities)
    mu_mat = _build_mu_matrix(mu_models, X_impl, K)

    n = X_impl.shape[0]
    Gamma = np.zeros((n, K), dtype=float)
    for a in actions:
        a_int = int(a)
        mask_a = (D_impl == a_int).astype(float)
        mu_a = mu_mat[:, a_int]
        e_a = e[a_int]
        Gamma[:, a_int] = mu_a + (mask_a / e_a) * (y_impl - mu_a)
    return Gamma


# =========================================================
# 1. 非 DR 版本：直接用 y 和 μ 做 counterfactual
# =========================================================

def evaluate_policy(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
    ):
    """
    K-action 非 DR policy evaluation：

        v_i = y_i                 if D_i == a_i
            = μ_{a_i}(x_i)        if D_i != a_i

    这里 μ_{a_i}(x_i) 由 outcome model 给出：
        a_i 是 segment-level policy 推荐的动作。
    """
    X_impl = np.asarray(X_impl)
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)

    actions, K = _infer_actions(D_impl, mu_models)
    mu_mat = _build_mu_matrix(mu_models, X_impl, K)  # shape (n, K)

    # 边界检查：确保 segment labels 在有效范围内
    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )
    
    # 根据 segment label 得到 policy 对每个样本的 action: a_i
    a_i = action[seg_labels_impl].astype(int)        # shape (n,)

    # 对应 policy action 的预测 μ_{a_i}(x_i)
    mu_a = mu_mat[np.arange(len(X_impl)), a_i]

    # factual: D_i = a_i → 用真实 y_i
    # counterfactual: D_i != a_i → 用 μ_{a_i}(x_i)
    v = np.where(D_impl == a_i, y_impl, mu_a)

    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


def evaluate_policy_dm_net(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
        propensities,
        treatment_cost: float = 0.0,
        reference_action: int = 0,
    ):
    """Direct method on net outcome: mu_{a_i}(x_i) - c·𝟙[a_i≠ref]."""
    X_impl = np.asarray(X_impl)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)
    ref = int(reference_action)
    c = float(treatment_cost)

    n = X_impl.shape[0]
    _, K = _infer_actions(D_impl, mu_models)
    mu_mat = _build_mu_matrix(mu_models, X_impl, K)

    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    a_i = action[seg_labels_impl].astype(int)
    v = mu_mat[np.arange(n), a_i]
    if c > 0:
        v = v - np.where(a_i != ref, c, 0.0)

    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


def evaluate_policy_ipw_net(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
        propensities,
        treatment_cost: float = 0.0,
        reference_action: int = 0,
    ):
    """Gross IPW minus the known cost of each recommended action."""
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)
    ref = int(reference_action)
    c = float(treatment_cost)

    n = len(y_impl)
    actions = np.unique(D_impl)
    e = _get_propensity_per_action(D_impl, actions, propensities)

    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    a_i = action[seg_labels_impl].astype(int)
    p_a = e[a_i]
    indicator = (D_impl == a_i).astype(float)
    contrib = indicator / p_a * y_impl - c * (a_i != ref)
    value_mean = float(contrib.mean())

    return {
        "value_mean": value_mean,
        "value_sum": float(value_mean * n),
    }


def dm_net_from_gross_dm(
    dm_gross: float,
    treat_rate: float,
    treatment_cost: float,
) -> float:
    """
    Net DM from gross DM and treatment rate (exact when cost is per-treatment).

    dm_net = mean(mu_{a_i}) - c * P(a_i != ref)
           = dm_gross - c * treat_rate
    """
    dm = float(dm_gross)
    tr = float(treat_rate)
    c = float(treatment_cost)
    if not np.isfinite(dm) or not np.isfinite(tr):
        return float("nan")
    return dm - c * tr if c > 0 else dm


def evaluate_ipw_net_from_impl(
    impl: dict,
    algo: str,
    treatment_cost: float,
    *,
    reference_action: int = 0,
    propensities=None,
):
    """Offline IPW net-profit evaluation from a saved implementation block."""
    D = np.asarray(impl["D"], dtype=int)
    y = np.asarray(impl["y"], dtype=float)
    actions = impl.get("actions", {})
    if algo not in actions:
        raise KeyError(f"implementation.actions missing {algo!r}")
    a_i = np.asarray(actions[algo], dtype=int)
    ref = int(reference_action)
    c = float(treatment_cost)

    action_levels = np.unique(D)
    e = _get_propensity_per_action(D, action_levels, propensities)
    p_a = e[a_i]
    indicator = (D == a_i).astype(float)
    contrib = indicator / p_a * y - c * (a_i != ref)
    return {
        "value_mean": float(contrib.mean()),
        "value_sum": float(contrib.sum()),
    }


# =========================================================
# 3. 传统 DR 版本（不区分 factual / counterfactual）
# =========================================================

def evaluate_policy_dr(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
        propensities, *, mu_matrix=None,
    ):
    """
    K-action doubly-robust off-policy evaluation.

    多动作的自然推广：
        - μ_d(i) = μ_{D_i}(x_i)
        - μ_pi(i) = μ_{a_i}(x_i)
        - p_a(i) = e_{a_i}   (行为策略对 a_i 的概率，简单起见假设与 X 无关)
        - v_i = μ_pi(i) + 1{D_i = a_i} / p_a(i) * (y_i - μ_d(i))
    """
    X_impl = np.asarray(X_impl)
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)

    n = X_impl.shape[0]

    # 1. 动作空间 & propensity
    actions, K = _infer_actions(D_impl, mu_models)
    e = _get_propensity_per_action(D_impl, actions, propensities)  # (K,)

    # 2. μ_a(x_i) 矩阵
    mu_mat = _build_mu_matrix(mu_models, X_impl, K) if mu_matrix is None else mu_matrix
    if mu_mat.shape != (n, K):
        raise ValueError("Implementation prediction matrix does not match the cohort or action space")

    # 边界检查：确保 segment labels 在有效范围内
    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    # 3. policy 的 action a_i = π(X_i)
    a_i = action[seg_labels_impl].astype(int)

    # 4. μ_d(i) 和 μ_pi(i)
    mu_d = mu_mat[np.arange(n), D_impl]    # μ_{D_i}(x_i)
    mu_pi = mu_mat[np.arange(n), a_i]      # μ_{π(X_i)}(x_i)

    p_a = e[a_i]                           # p_{π(X_i)}(X_i) ≈ e_{a_i}
    indicator = (D_impl == a_i).astype(float)

    v = mu_pi + indicator / p_a * (y_impl - mu_d)

    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


def _dr_net_per_user_values(
    D_impl,
    y_impl,
    mu_mat,
    a_i,
    propensities,
    treatment_cost: float,
    reference_action: int = 0,
) -> np.ndarray:
    """
    AIPW / DR net-profit per-user values.

    v_i = (μ_{a_i} - c·𝟙[a_i≠ref])
        + 𝟙{D_i=a_i}/e_{a_i} · (y_i - μ_{D_i})
    """
    D_impl = np.asarray(D_impl, dtype=int)
    y_impl = np.asarray(y_impl, dtype=float)
    mu_mat = np.asarray(mu_mat, dtype=float)
    a_i = np.asarray(a_i, dtype=int)
    n = len(y_impl)
    ref = int(reference_action)
    c = float(treatment_cost)

    actions = np.unique(D_impl)
    e = _get_propensity_per_action(D_impl, actions, propensities)

    mu_d = mu_mat[np.arange(n), D_impl]
    mu_pi = mu_mat[np.arange(n), a_i]
    p_a = e[a_i]
    indicator = (D_impl == a_i).astype(float)

    cost_a = np.where(a_i != ref, c, 0.0) if c > 0 else 0.0
    return mu_pi + indicator / p_a * (y_impl - mu_d) - cost_a


def evaluate_policy_dr_net(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
        propensities,
        treatment_cost: float = 0.0,
        reference_action: int = 0,
    ):
    """Cost-adjusted AIPW / DR policy evaluation."""
    X_impl = np.asarray(X_impl)
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)

    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    _, K = _infer_actions(D_impl, mu_models)
    mu_mat = _build_mu_matrix(mu_models, X_impl, K)
    a_i = action[seg_labels_impl].astype(int)
    v = _dr_net_per_user_values(
        D_impl,
        y_impl,
        mu_mat,
        a_i,
        propensities,
        treatment_cost,
        reference_action=reference_action,
    )
    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


def evaluate_dr_net_from_impl(
    impl: dict,
    algo: str,
    treatment_cost: float,
    *,
    reference_action: int = 0,
    propensities=None,
):
    """Offline AIPW / DR net evaluation from saved implementation block."""
    D = np.asarray(impl["D"], dtype=int)
    y = np.asarray(impl["y"], dtype=float)
    actions = impl.get("actions", {})
    if algo not in actions:
        raise KeyError(f"implementation.actions missing {algo!r}")
    mu_impl = impl.get("mu_impl")
    if mu_impl is None:
        raise KeyError(
            "implementation block missing 'mu_impl'; re-run run_sims with "
            "save_offline_data=True using an updated run_sims.py."
        )
    a_i = np.asarray(actions[algo], dtype=int)
    mu_mat = np.asarray(mu_impl, dtype=float)
    if mu_mat.shape[0] != len(D):
        raise ValueError(
            f"mu_impl rows {mu_mat.shape[0]} != n_impl {len(D)}"
        )
    if a_i.max() >= mu_mat.shape[1]:
        raise ValueError(
            f"action {a_i.max()} out of range for mu_impl with K={mu_mat.shape[1]}"
        )

    v = _dr_net_per_user_values(
        D,
        y,
        mu_mat,
        a_i,
        propensities,
        treatment_cost,
        reference_action=reference_action,
    )
    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


# =========================================================
# 4. Direct Method（纯 μ，不用 Y）
# =========================================================

def evaluate_policy_dm(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models,
        action,
        propensities, *, mu_matrix=None,
    ):
    """
    Direct Method (regression) policy evaluation：只用 μ，不用 Y / propensity。

        V_hat = (1/n) * sum_i μ_{a_i}(x_i),  a_i = π(X_i)

    签名与其它 evaluator 对齐（D_impl / y_impl / propensities 未使用）。
    """
    X_impl = np.asarray(X_impl)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)

    n = X_impl.shape[0]
    _, K = _infer_actions(D_impl, mu_models)
    mu_mat = _build_mu_matrix(mu_models, X_impl, K) if mu_matrix is None else mu_matrix
    if mu_mat.shape != (n, K):
        raise ValueError("Implementation prediction matrix does not match the cohort or action space")

    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    a_i = action[seg_labels_impl].astype(int)
    v = mu_mat[np.arange(n), a_i]

    return {
        "value_mean": float(v.mean()),
        "value_sum": float(v.sum()),
    }


# =========================================================
# 5. 纯 IPW 版本
# =========================================================

def evaluate_policy_ipw(
        X_impl, D_impl, y_impl,
        seg_labels_impl,
        mu_models, # placeholder, no use
        action,
        propensities,
    ):
    """
    纯 IPW policy evaluation，只用 y，不用 outcome model / Gamma。

    多动作版公式：
        V_hat = (1/n) * sum_i [ 1{D_i = a_i} / p_{a_i} * y_i ]

    其中 p_{a_i} = 行为策略对动作 a_i 的概率（propensities 提供）。
    """
    D_impl = np.asarray(D_impl).astype(int)
    y_impl = np.asarray(y_impl, dtype=float)
    seg_labels_impl = np.asarray(seg_labels_impl, dtype=int)
    action = np.asarray(action, dtype=int)

    n = len(y_impl)

    # 1. 动作空间 & propensity
    actions = np.unique(D_impl)
    max_a = int(actions.max())
    K = max_a + 1
    e = _get_propensity_per_action(D_impl, actions, propensities)  # (K,)

    # 边界检查：确保 segment labels 在有效范围内
    if seg_labels_impl.max() >= len(action):
        raise ValueError(
            f"Segment label {seg_labels_impl.max()} exceeds action array length {len(action)}. "
            f"Expected seg_labels in [0, {len(action)-1}]."
        )

    # 2. policy 决策 a_i
    a_i = action[seg_labels_impl].astype(int)

    # 3. 对应 policy action 的概率 p_{a_i}
    p_a = e[a_i]  # p_{π(X_i)}

    # 4. IPW 权重，只在 D==a 时非 0
    indicator = (D_impl == a_i).astype(float)
    w = indicator / p_a

    contrib = w * y_impl
    value_mean = float(contrib.mean())

    return {
        "value_mean": value_mean,
        "value_sum": float(value_mean * n),
    }


def evaluate_policy_for_random_baseline(X_impl, D_impl, y_impl, a_random, mu_models, propensities):
    """Evaluate the realized random policy using multi-action AIPW."""
    return evaluate_policy_dr(
        X_impl, D_impl, y_impl, np.arange(len(y_impl)), mu_models, a_random, propensities,
    )
