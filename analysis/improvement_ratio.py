"""DAS policy-value gaps expressed as percentages of the comparator value."""

from math import isfinite


def percent_of_comparator(gap: float, comparator_value: float) -> float:
    if not isfinite(gap) or not isfinite(comparator_value) or abs(comparator_value) < 1e-12:
        return float("nan")
    return 100.0 * gap / comparator_value


def das_improvement_ratio(das_value: float, comparator_value: float) -> float:
    return percent_of_comparator(das_value - comparator_value, comparator_value)
