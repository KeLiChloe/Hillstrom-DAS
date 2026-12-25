"""STZ (Simester, Timoshenko, and Zoumpoulis) advantage evaluators.

Two Y-only variants on logged implementation data:

  STZ_basic  (V_dast - V_comp) / |V_comp| * 100 on the full implementation set
             (factual means, no disagreement filter).

  STZ_VR     Compare factual outcomes within each ordered pair of recommendations
             on the disagreement set. Weight by each stratum's population share
             and divide by the comparator's post-stratified policy value.

Also: factual net profit and treatment rate for cost-sweep analysis.
"""

from __future__ import annotations

import numpy as np

if __package__:
    from .improvement_ratio import percent_of_comparator
else:
    from improvement_ratio import percent_of_comparator

REFERENCE_ACTION = 0


def _impl_arrays(run: dict, algo_dast: str, algo_comp: str):
    """Return (D, y, a_dast, a_comp) or None if implementation data is missing."""
    impl = run.get("implementation")
    if impl is None:
        return None

    actions = impl.get("actions", {})
    if algo_dast not in actions or algo_comp not in actions:
        return None

    D = np.asarray(impl["D"], dtype=int)
    y = np.asarray(impl["y"], dtype=float)
    a_dast = np.asarray(actions[algo_dast], dtype=int)
    a_comp = np.asarray(actions[algo_comp], dtype=int)

    if len(D) == 0:
        return None
    return D, y, a_dast, a_comp


def STZ_basic(
    run: dict,
    algo_dast: str,
    algo_comp: str,
) -> float:
    """
    Basic STZ advantage (no disagreement filter).

    On the full implementation set:
      V_dast = mean(y | D == a_dast)
      V_comp = mean(y | D == a_comp)
      advantage = (V_dast - V_comp) / |V_comp| * 100

    Returns np.nan if implementation data or factual subsets are missing.
    """
    arrays = _impl_arrays(run, algo_dast, algo_comp)
    if arrays is None:
        return np.nan

    D, y, a_dast, a_comp = arrays

    dast_factual = D == a_dast
    if dast_factual.sum() == 0:
        return np.nan
    v_dast = float(y[dast_factual].mean())

    comp_factual = D == a_comp
    if comp_factual.sum() == 0:
        return np.nan
    v_comp = float(y[comp_factual].mean())

    return percent_of_comparator(v_dast - v_comp, abs(v_comp))


def STZ_basic_many(run: dict, algo_dast: str, comparators: list[str]):
    """Yield basic STZ advantages, evaluating the reference policy once per run."""
    v_dast = matched_action_value(run, algo_dast)
    if not np.isfinite(v_dast):
        return
    for algo in comparators:
        v_comp = matched_action_value(run, algo)
        yield algo, percent_of_comparator(v_dast - v_comp, abs(v_comp))


def STZ_VR(
    run: dict,
    algo_dast: str,
    algo_comp: str,
) -> float:
    """Paired-action post-stratified advantage, as a percent of comparator value."""
    arrays = _impl_arrays(run, algo_dast, algo_comp)
    if arrays is None:
        return np.nan
    return _stz_vr_advantage(*arrays)


def _mean_by_stratum(strata, y, selected, sizes):
    counts = np.bincount(strata[selected], minlength=len(sizes))
    totals = np.bincount(strata[selected], weights=y[selected], minlength=len(sizes))
    active = sizes > 0
    if np.any(counts[active] == 0):
        return None
    return totals[active] / counts[active]


def _disagreement_delta(D, y, a_dast, a_comp) -> float:
    """Compare logged outcomes within each ordered pair of recommended actions."""
    disagree = a_dast != a_comp
    if not disagree.any():
        return 0.0
    n_actions = int(max(a_dast.max(), a_comp.max())) + 1
    dast = a_dast[disagree]
    comp = a_comp[disagree]
    logged = D[disagree]
    outcomes = y[disagree]
    strata = dast * n_actions + comp
    sizes = np.bincount(strata)
    dast_means = _mean_by_stratum(strata, outcomes, logged == dast, sizes)
    comp_means = _mean_by_stratum(strata, outcomes, logged == comp, sizes)
    if dast_means is None or comp_means is None:
        return float("nan")
    return float(np.dot(sizes[sizes > 0], dast_means - comp_means) / len(D))


def _stz_vr_advantage(D, y, a_dast, a_comp):
    if np.array_equal(a_dast, a_comp):
        return 0.0
    delta = _disagreement_delta(D, y, a_dast, a_comp)
    sizes = np.bincount(a_comp)
    means = _mean_by_stratum(a_comp, y, D == a_comp, sizes)
    if means is None:
        return float("nan")
    comparator_value = np.dot(sizes[sizes > 0], means) / len(D)
    return percent_of_comparator(delta, abs(comparator_value))


def matched_action_value(run: dict, algo: str, *, variance_reduced: bool = False) -> float:
    """Estimate a policy's absolute value, anchoring VR to the all-control policy."""
    arrays = _impl_action_array(run, algo)
    if arrays is None:
        return np.nan
    D, y, actions = arrays
    if variance_reduced:
        control = D == REFERENCE_ACTION
        if not control.any():
            return np.nan
        reference = np.full_like(actions, REFERENCE_ACTION)
        return float(y[control].mean()) + _disagreement_delta(D, y, actions, reference)
    matched = D == actions
    return float(y[matched].mean()) if matched.any() else np.nan


def _factual_net_mean(y, a_policy, D, treatment_cost, reference_action=REFERENCE_ACTION):
    factual = D == a_policy
    if factual.sum() == 0:
        return float("nan")
    c = float(treatment_cost)
    ref = int(reference_action)
    if c > 0:
        net = y[factual] - c * (a_policy[factual] != ref)
    else:
        net = y[factual]
    return float(net.mean())


def STZ_basic_net(
    run: dict,
    algo_dast: str,
    algo_comp: str,
    treatment_cost: float,
    *,
    reference_action: int = REFERENCE_ACTION,
) -> float:
    """STZ_basic on factual net outcome (y - c·𝟙[treat])."""
    arrays = _impl_arrays(run, algo_dast, algo_comp)
    if arrays is None:
        return np.nan

    D, y, a_dast, a_comp = arrays
    v_dast = _factual_net_mean(y, a_dast, D, treatment_cost, reference_action)
    v_comp = _factual_net_mean(y, a_comp, D, treatment_cost, reference_action)
    if not np.isfinite(v_dast) or not np.isfinite(v_comp):
        return np.nan
    return percent_of_comparator(v_dast - v_comp, abs(v_comp))


def STZ_VR_net(
    run: dict,
    algo_dast: str,
    algo_comp: str,
    treatment_cost: float,
    *,
    reference_action: int = REFERENCE_ACTION,
) -> float:
    """Apply the same post-stratified comparison to logged net outcomes."""
    arrays = _impl_arrays(run, algo_dast, algo_comp)
    if arrays is None:
        return np.nan
    D, y, a_dast, a_comp = arrays
    net_y = y - float(treatment_cost) * (D != reference_action)
    return _stz_vr_advantage(D, net_y, a_dast, a_comp)


def _impl_action_array(run: dict, algo: str):
    """Return (D, y, a) from implementation block, or None."""
    impl = run.get("implementation")
    if impl is None:
        return None
    actions = impl.get("actions", {})
    if algo not in actions:
        return None
    D = np.asarray(impl["D"], dtype=int)
    y = np.asarray(impl["y"], dtype=float)
    a = np.asarray(actions[algo], dtype=int)
    if len(D) == 0:
        return None
    return D, y, a


def treatment_rate(
    run: dict,
    algo: str,
    *,
    reference_action: int = REFERENCE_ACTION,
) -> float:
    """
    Fraction of implementation users assigned a non-reference action.

    Returns a value in [0, 1]; multiply by 100 for percent.
    """
    arrays = _impl_action_array(run, algo)
    if arrays is None:
        return float("nan")
    _, _, a = arrays
    return float(np.mean(a != int(reference_action)))


def factual_net_profit(
    run: dict,
    algo: str,
    treatment_cost: float,
    *,
    reference_action: int = REFERENCE_ACTION,
) -> float:
    """
    Factual mean net outcome on users where logged D matches policy action.

    net_i = y_i - c * 1[a_i != reference_action]
    V = mean(net_i | D_i == a_i)

    treatment_cost must be in the same units as y (e.g. c = 10/50 when y is 0/1).
    """
    arrays = _impl_action_array(run, algo)
    if arrays is None:
        return float("nan")
    D, y, a = arrays
    c = float(treatment_cost)
    ref = int(reference_action)
    factual = D == a
    if factual.sum() == 0:
        return float("nan")
    net = y[factual] - c * (a[factual] != ref)
    return float(net.mean())


def net_profit_advantage(
    run: dict,
    algo_dast: str,
    algo_comp: str,
    treatment_cost: float,
    *,
    reference_action: int = REFERENCE_ACTION,
) -> float:
    """
    (net_profit_dast - net_profit_comp) / |net_profit_comp| * 100
    using factual_net_profit on each algorithm's recommended action.
    """
    v_dast = factual_net_profit(
        run, algo_dast, treatment_cost, reference_action=reference_action
    )
    v_comp = factual_net_profit(
        run, algo_comp, treatment_cost, reference_action=reference_action
    )
    return percent_of_comparator(v_dast - v_comp, abs(v_comp))


# Backward-compatible alias: historical STZ_evaluator == STZ_VR.
STZ_evaluator = STZ_VR
