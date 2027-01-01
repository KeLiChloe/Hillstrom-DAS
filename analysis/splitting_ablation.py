"""Predictive split scoring within the DAS best-first tree framework."""

import numpy as np
from scipy.special import xlogy

from dast import DASTree
from dast_prefix import FeatureBins, variance_finalists


def binary_log_loss(successes, counts):
    """Sum Bernoulli losses at the maximum-likelihood arm rates."""
    rates = np.divide(successes, counts, out=np.zeros_like(successes, dtype=float), where=counts > 0)
    return -(xlogy(successes, rates) + xlogy(counts - successes, 1 - rates)).sum(axis=-1)


class PredictiveSplitTree(DASTree):
    def _find_best_split(self, node):
        indices = node.indices
        arms = self.D[indices, None] == self.actions
        successes = arms & (self.y[indices, None] == 1)
        counts = arms.sum(axis=0)
        totals = successes.sum(axis=0)
        parent_loss = binary_log_loss(totals, counts)
        best_gain = -np.inf
        ties = []
        for feature in range(self.x.shape[1]):
            if feature not in self._bins:
                self._bins[feature] = FeatureBins(self.x[:, feature], self.H[feature])
            bins = self._bins[feature]
            ids = bins.ids[indices]
            left = bins.counts(ids, arms)[:-1]
            right = counts - left
            valid = (np.minimum(left, right) >= self.min_leaf_size).all(axis=1)
            if not valid.any():
                continue
            left_y = bins.counts(ids, successes)[:-1]
            gains = parent_loss - (binary_log_loss(left_y, left) +
                                   binary_log_loss(totals - left_y, right))
            for threshold, pos in zip(bins.thresholds, bins.positions):
                if not valid[pos]:
                    continue
                gain = gains[pos]
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    ties = [(feature, threshold)]
                elif abs(gain - best_gain) <= 1e-9:
                    ties.append((feature, threshold))

        if not ties:
            return None, -np.inf, -parent_loss

        def partition(candidate):
            feature, threshold = candidate
            left = self.x[indices, feature] <= threshold
            return indices[left], indices[~left]

        node.best_candidate_count = len(ties)
        finalists = variance_finalists(self.variance_x, indices, ties, self._bins)
        winner = (finalists[0] if len(finalists) == 1 else
                  max(finalists, key=lambda cut: self._tie_score(indices, *partition(cut))))
        return (*winner, *partition(winner)), float(best_gain), -parent_loss
