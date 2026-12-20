"""Public algorithm names and their fixed segment-level action estimators."""

DAS_ACTIONS = {
    "dast-logistic-action": "logistic",
    "dast-dim-action": "diff_in_means",
    "dast-dr-action": "gamma",
}


def das_methods(algorithms, default):
    """Keep the original dast key for legacy runs and explicit --action_method."""
    return {key: DAS_ACTIONS.get(key, default) for key in algorithms
            if key == "dast" or key in DAS_ACTIONS}
