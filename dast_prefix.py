"""Sufficient statistics for DAST splits. All row numbers here are node-local."""

import numpy as np

from estimation import gamma_with_action_cost
from shared_fits import cached


class FeatureBins:
    """Precompute (previous threshold, threshold] membership once per tree.

    The compact bin IDs replace the sorted row lists for additive statistics.
    Keep the caller's candidate order for the sequential gain tie-break.
    """

    def __init__(self, column, thresholds):
        self.thresholds = list(thresholds)
        grid, self.positions = np.unique(self.thresholds, return_inverse=True)
        self.size = len(grid) + 1
        self.ids = np.searchsorted(grid, column, side="left").astype(
            np.min_scalar_type(len(grid))
        )

    def counts(self, ids, observed):
        by_bin = np.zeros((self.size, observed.shape[1]), dtype=np.int64)
        np.add.at(by_bin, ids, observed)
        return by_bin.cumsum(axis=0)

    def prefix(self, ids, values):
        by_bin = np.zeros((self.size, values.shape[1]), dtype=np.longdouble)
        np.add.at(by_bin, ids, values)
        return by_bin.cumsum(axis=0)


class SplitStats:
    """Per-row contributions shared by every feature of one node."""

    def __init__(self, tree, indices, bins=None):
        self.tree = tree
        self.split_actions = {}
        self.bins = bins if bins is not None else {}
        self.indices = indices
        y = tree.y[indices]
        gamma = tree.gamma[indices]
        self.observed = tree.D[indices, None] == tree.actions
        self.dim = tree.action_method == "diff_in_means"
        self.outcomes = np.where(self.observed, y[:, None], 0.) if self.dim else gamma
        # The score used to choose an action and the value assigned to it
        # are different statistics, even for DIM + hybrid.
        raw = (np.where(self.observed, y[:, None], gamma)
               if tree.value_type_dast == "hybrid" else gamma)
        self.values = gamma_with_action_cost(raw, tree.actions, tree.treatment_cost)
        self.exact_means = np.all((self.outcomes == 0) | (self.outcomes == 1))
        self.counts = self.observed.sum(axis=0)
        self.total_outcomes = self.outcomes.sum(axis=0, dtype=np.longdouble)
        self.total_values = self.values.sum(axis=0, dtype=np.longdouble)
        # Guard comparisons close to a decision boundary against changes in
        # summation order (long-double prefix vs NumPy's original reduction).
        rounding = 32 * np.finfo(float).eps + 2 * len(y) * np.finfo(np.longdouble).eps
        self.mean_error = rounding * np.abs(self.outcomes).sum(axis=0)
        self.gain_error = float(2 * rounding * np.abs(self.values).sum())
        self.logistic_pairs = None
        if tree.action_method == "logistic" and tree._action_key is not None:
            # One entry per ordered node, not one disk operation per threshold.
            if tree._share_scores:
                scores = cached("dast-split-scores", (tree._action_key, indices),
                                lambda: self._node_pairs(tree._node_scores))
                self.logistic_pairs = {
                    j: [(tree._choose_action(left), tree._choose_action(right))
                        for left, right in pairs] for j, pairs in scores.items()
                }
            else:
                self.logistic_pairs = cached("dast-actions", (tree._action_key, indices),
                                             self._node_pairs)

    def _values_at(self, sums, counts, values, ids, cuts, left):
        tree = self.tree
        def original_action(cut):
            mask = ids <= cut if left else ids > cut
            return tree._get_node_action(self.indices[mask])

        denom = counts if self.dim else counts.sum(axis=1, keepdims=True)
        means = sums.astype(float) / denom
        cost = max(0., tree.treatment_cost)
        # Match estimation._cost_adjusted_argmax, including strict binary
        # subtraction and first-action priority for equal scores.
        if tree.K == 2 and cost > 0:
            margin = (means[:, 1] - means[:, 0]) - cost
            actions = (margin > 0).astype(int)
            gap = np.abs(margin)
        else:
            means[:, 1:] -= cost
            actions = means.argmax(axis=1)
            if tree.K > 1:
                top = np.partition(means, -2, axis=1)
                gap = top[:, -1] - top[:, -2]

        if not self.exact_means and tree.K > 1:
            uncertain = gap <= 2 * (self.mean_error / denom).max(axis=1)
            for i in np.flatnonzero(uncertain):
                actions[i] = original_action(cuts[i])
        return values[np.arange(len(actions)), actions]

    def _cuts(self, j):
        tree = self.tree
        if j not in self.bins:
            self.bins[j] = FeatureBins(tree.x[:, j], tree.H[j])
        bins = self.bins[j]
        if not bins.thresholds:
            return
        ids = bins.ids[self.indices]
        # The last bin ends at +infinity, not an actual candidate.
        lc = bins.counts(ids, self.observed)[:-1]
        rc = self.counts - lc
        valid = (np.minimum(lc, rc) >= tree.min_leaf_size).all(axis=1)
        cuts = np.flatnonzero(valid)
        if not len(cuts):
            return
        return bins, ids, lc, rc, valid, cuts

    def _pairs(self, ids, cuts, evaluate=None):
        evaluate = evaluate or self.tree._get_node_action
        return [(evaluate(self.indices[ids <= cut]),
                 evaluate(self.indices[ids > cut])) for cut in cuts]

    def _node_pairs(self, evaluate=None):
        pairs = {}
        for j in range(self.tree.x.shape[1]):
            data = self._cuts(j)
            if data is not None:
                _, ids, lc, _, _, cuts = data
                sizes = lc[cuts].sum(axis=1)
                pairs[j] = self._pairs(ids, cuts[np.r_[True, sizes[1:] != sizes[:-1]]], evaluate)
        return pairs

    def candidates(self, j):
        """Yield admissible thresholds in H[j] order, even for unsorted H."""
        tree = self.tree
        data = self._cuts(j)
        if data is None:
            return
        bins, ids, lc, rc, valid, cuts = data
        lv = bins.prefix(ids, self.values)[cuts]
        if tree.action_method == "logistic":
            # For one feature these left sets are nested. Equal sizes imply
            # identical rows in identical input order, including on the right.
            sizes = lc[cuts].sum(axis=1)
            first = np.r_[True, sizes[1:] != sizes[:-1]]
            group = first.cumsum() - 1
            pairs = (self._pairs(ids, cuts[first]) if self.logistic_pairs is None
                     else self.logistic_pairs[j])
            actions = np.asarray(pairs)[group]
            rows = np.arange(len(cuts))
            left = lv[rows, actions[:, 0]]
            right = (self.total_values - lv)[rows, actions[:, 1]]
            by_cut = {cut: pairs[g] for cut, g in zip(cuts, group)}
        else:
            ls = bins.prefix(ids, self.outcomes)[cuts]
            rs = self.total_outcomes - ls
            left = self._values_at(ls, lc[cuts], lv, ids, cuts, True)
            right = self._values_at(rs, rc[cuts], self.total_values - lv, ids, cuts, False)
        totals = np.empty(len(valid))
        totals[cuts] = left + right
        for threshold, pos in zip(bins.thresholds, bins.positions):
            if valid[pos]:
                if tree.action_method == "logistic":
                    self.split_actions[j, threshold] = by_cut[pos]
                yield threshold, totals[pos]


def variance_finalists(x, indices, ties, bins):
    """Shortlist large gain ties using additive moments, preserving scan order.

    Many cuts prescribe the same action on both sides. Computing np.var for
    every such cut would reintroduce a full matrix scan per threshold. For a
    child of size m, the trace of its sample covariance is
    (sum ||z||² - ||sum z||² / m) / (m - 1), with z centered at the parent.
    The caller scores close finalists again on their raw rows.
    """
    if len(ties) <= 8:
        return ties
    n = len(indices)
    z = x[indices].astype(float, copy=False)
    center = z.mean(axis=0)
    z -= center
    squared = np.einsum("ij,ij->i", z, z)
    total = z.sum(axis=0)
    total_sq = squared.sum()
    # On badly offset inputs NumPy's uncentered child means can lose
    # significant precision. Use the original variance rule for all ties.
    if not np.isfinite(total_sq) or n ** 2 * np.finfo(float).eps * (center @ center) > total_sq:
        return ties
    penalties = np.empty(len(ties))
    start = 0
    while start < len(ties):
        j = ties[start][0]
        end = start + 1
        while end < len(ties) and ties[end][0] == j:
            end += 1
        feature = bins[j]
        ids = feature.ids[indices]
        positions = dict(zip(feature.thresholds, feature.positions))
        cuts = [positions[t] for _, t in ties[start:end]]
        sizes = np.bincount(ids.astype(np.intp), minlength=feature.size).cumsum()[cuts]
        by_bin = np.zeros((feature.size, z.shape[1]))
        np.add.at(by_bin, ids, z)
        sums = by_bin.cumsum(axis=0)[cuts]
        ss = np.bincount(ids.astype(np.intp), weights=squared, minlength=feature.size).cumsum()[cuts]
        penalty = np.zeros(len(sizes))
        for m, s, q in ((sizes, sums, ss), (n - sizes, total - sums, total_sq - ss)):
            residual = q - np.einsum("ij,ij->i", s, s) / m
            penalty += np.where(m > 1, residual * m / np.maximum(m - 1, 1), 0.)
        penalties[start:end] = penalty
        start = end
    # Include near-equal reductions so roundoff cannot arbitrarily reorder ties.
    tolerance = 64 * np.finfo(float).eps * n * total_sq
    return [ties[i] for i in np.flatnonzero(penalties <= penalties.min() + tolerance)]
