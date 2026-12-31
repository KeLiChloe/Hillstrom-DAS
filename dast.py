# dast.py

"""
DAST (Decision-Aware Segmentation Tree)

Best-first tree growth: starting from a single root leaf, greedily expand
the leaf whose best admissible split gives the largest DR-value gain, until
M leaves are reached or no admissible split exists.

- 输入：X, y, D, Gamma
- Gamma: doubly robust score matrix, shape (N, K), 第 a 列对应 action a ∈ {0,...,K-1}
- 候选阈值: H = {H_j}_j, H_j 是 feature j 上的候选 split points
"""

import copy
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from dast_prefix import SplitStats, variance_finalists
from shared_fits import cached, cost_sweep, digest, enabled
from estimation import (
    DEFAULT_LOGISTIC_ACTION_C, _action_for_subset, _logistic_design, gamma_with_action_cost,
    _logistic_scores, _logistic_action_from_scores,
)


class DASTNode:
    """Node in a DAST tree."""

    def __init__(self, indices, depth=0):
        self.indices = indices
        self.depth = depth
        self.value = None          # V̂(node), cached during build

        # split info (None for leaves)
        self.split_feature = None
        self.split_threshold = None
        self.left = None
        self.right = None
        self.is_leaf = True

        # segment id assigned after build
        self.segment_id = None
        self.best_candidate_count = 0
        self.action = None
        self.split_actions = None


class DASTree:
    """
    Decision-aware segmentation tree: best-first growth to M leaves.

    只负责 segmentation：
    - build(M):  直接 best-first 生长到 M 个叶子（无需事后剪枝）
    - assign(X): 对任意 X 返回 segment_id
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        D: np.ndarray,
        gamma: np.ndarray,
        candidate_thresholds,
        min_leaf_size: int,
        value_type_dast: str,
        action_method: str,
        treatment_cost: float = 0.0,
        *,
        logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
        standardize_logistic: bool = False,
        standardize_variance: bool = False,
    ):
        """
        Parameters
        ----------
        x : (N, d) features
        y : (N,) outcomes
        D : (N,) treatments, integer-coded 0, 1, ..., K-1
        gamma : (N, K) DR score matrix, column a corresponds to action a
        candidate_thresholds : dict of length d,
            H[j] is an iterable of candidate split thresholds for feature j
        min_leaf_size : int
            minimum samples per treatment in each leaf (StatisticallyAdmissible)
        value_type_dast : str
            'hybrid' or 'dr' — how to evaluate node value given the chosen action
        action_method : str
            'diff_in_means', 'gamma', or 'logistic' — how to choose the best
            action for each node (decoupled from value evaluation)
        """
        self.x = x
        # Thresholds and assignment always use x. Fit once per training fold/tree.
        scale_action = standardize_logistic and action_method == "logistic"
        scaled = StandardScaler().fit_transform(x) if scale_action or standardize_variance else x
        self.action_x = scaled if scale_action else x
        self.variance_x = scaled if standardize_variance else x
        self.y = y
        self.D = D.astype(int)
        self.gamma = gamma
        self.H = candidate_thresholds
        self.min_leaf_size = min_leaf_size
        self.value_type_dast = value_type_dast
        self.action_method = action_method
        self.logistic_action_c = logistic_action_c
        self.treatment_cost = float(treatment_cost)

        self.actions = np.unique(self.D)
        self.K = int(self.gamma.shape[1])

        assert len(self.actions) == self.K, (
            f"D contains actions {self.actions.tolist()} but gamma has {self.K} columns; "
            "all K actions must appear in training data."
        )

        self.root: DASTNode | None = None
        self.leaf_nodes: list[DASTNode] = []
        self._bins = None
        self._design = None
        self._action_cache = None
        self._share_scores = False
        self._action_key = None

    # ======================================================================
    # Public API
    # ======================================================================

    def build(self, M: int, debug: bool = False):
        """
        Best-first grow tree to exactly M leaves (Algorithm 1: BuildTree).

        Starting from a single root leaf, greedily expand the leaf whose
        best admissible split gives the largest DR-value gain, until
        exactly M leaves are reached or no admissible split exists
        (min_leaf_size constraint). Positive, zero and negative gains are allowed.

        Parameters
        ----------
        M     : target number of leaves
        debug : print split details when True
        """
        self._reset_tree()

        if debug:
            print(f"\n{'='*60}")
            print(f"Building DAST Tree  (N={self.x.shape[0]}, target M={M})")
            print(f"{'='*60}")

        try:
            self._grow_to(M, {})
            self._finalize_leaves()
        finally:
            self._bins = None
            self._design = None
            self._action_cache = None
            self._action_key = None

    def iter_leaf_counts(self, candidates):
        """Grow one tree and yield each target in increasing order.

        The caller must score the current tree before advancing the iterator.
        If growth stalls, later targets use the same terminal tree.
        """
        self._reset_tree()
        split_cache = {}
        can_grow = True
        try:
            for M in sorted(set(candidates)):
                if can_grow:
                    can_grow = self._grow_to(M, split_cache)
                    self._finalize_leaves()
                yield M
        finally:
            self._bins = None
            self._design = None
            self._action_cache = None
            self._action_key = None

    def _reset_tree(self):
        self._searched_ties = []
        self._applied_ties = []
        self._leaf_ties = []
        self._bins = {}
        self.root = DASTNode(np.arange(self.x.shape[0]), depth=0)
        self.leaf_nodes = [self.root]
        if self.action_method == "logistic":
            self._design = _logistic_design(self.action_x, self.D, self.K)
            self._action_cache = {}
            if enabled():
                # Only unconstrained arm scores are independent of both cost and Gamma.
                self._share_scores = cost_sweep()
                root_key = digest(self.x, self.action_x, self.y, self.D, self.K,
                                  self.logistic_action_c, None if self._share_scores else self.treatment_cost)
                if self._share_scores:
                    scores = cached("dast-root-scores", (root_key,),
                                    lambda: self._node_scores(self.root.indices))
                    self.root.action = self._choose_action(scores)
                else:
                    self.root.action = cached("dast-root", (root_key,),
                                              lambda: self._get_node_action(self.root.indices))
                self._action_key = digest(root_key, self.H, self.min_leaf_size)

    def tie_stats(self):
        """One event per leaf with multiple best cuts, never per cache read."""
        def summarize(events):
            return {
                "tie_count": len(events),
                "candidate_counts": [count for count, _ in events],
                "zero_gain_tie_count": sum(abs(gain) <= 1e-9 for _, gain in events),
            }
        return {
            "n_leaves": len(self.leaf_nodes),
            "searched": summarize(self._searched_ties),
            "applied": summarize(self._applied_ties),
            "across_leaves": {
                "multi_candidate_steps": len(self._leaf_ties),
                "exact": summarize([(e, gain) for e, _, gain in self._leaf_ties if e > 1]),
                "within_1e_9": summarize([(n, gain) for _, n, gain in self._leaf_ties if n > 1]),
            },
        }

    def _grow_to(self, M: int, split_cache: dict) -> bool:
        while len(self.leaf_nodes) < M:
            candidates = []

            for leaf in self.leaf_nodes:
                # The leaf's training rows and candidate thresholds are fixed
                # until the leaf is split. Cache failed searches as well.
                if leaf not in split_cache:
                    split, gain, leaf.value = self._find_best_split(leaf)
                    if leaf.best_candidate_count > 1:
                        self._searched_ties.append((leaf.best_candidate_count, float(gain)))
                    split_cache[leaf] = (split, gain)
                split, gain = split_cache[leaf]

                if split is not None and gain > -np.inf:
                    candidates.append((leaf, gain))
            
            # Hard stop: no admissible split exists anywhere in the tree
            if not candidates:
                warnings.warn(
                    f"DAST terminates early with {len(self.leaf_nodes)} leaves "
                    f"(target M={M}): no admissible split satisfies min_leaf_size constraints.",
                    stacklevel=2,
                )
                return False

            best_global_gain = max(gain for _, gain in candidates)
            exact = [leaf for leaf, gain in candidates if gain == best_global_gain]
            near = [leaf for leaf, gain in candidates
                    if gain == best_global_gain or best_global_gain - gain <= 1e-9]
            best_leaf = exact[0]
            if len(candidates) > 1:
                self._leaf_ties.append((len(exact), len(near), float(best_global_gain)))
            best_split, selected_gain = split_cache[best_leaf]
            # Apply the best split
            feat, thresh, left_idx, right_idx = best_split
            if best_leaf.best_candidate_count > 1:
                self._applied_ties.append((best_leaf.best_candidate_count, float(selected_gain)))
            left_node = DASTNode(left_idx, depth=best_leaf.depth + 1)
            right_node = DASTNode(right_idx, depth=best_leaf.depth + 1)

            if best_leaf.split_actions is not None:
                left_node.action, right_node.action = best_leaf.split_actions
            best_leaf.is_leaf = False
            best_leaf.segment_id = None
            best_leaf.split_feature = feat
            best_leaf.split_threshold = thresh
            best_leaf.left = left_node
            best_leaf.right = right_node

            del split_cache[best_leaf]
            self.leaf_nodes.remove(best_leaf)
            self.leaf_nodes.append(left_node)
            self.leaf_nodes.append(right_node)

        return True

    def _leaf_value(self, leaf):
        if leaf.value is not None:
            return leaf.value
        if self.action_method == "logistic" and leaf.action is None:
            leaf.action = self._get_node_action(leaf.indices)
        return self._compute_node_value(leaf.indices, leaf.action)

    def can_reuse_logistic_actions(self):
        # The reference search may omit NaNs from both children, while assign()
        # routes them right. Keep the original policy refit in that case.
        return (self.action_method == "logistic"
                and sum(len(leaf.indices) for leaf in self.leaf_nodes) == len(self.x)
                and self.action_x.dtype == np.float64)

    def logistic_leaf_actions(self):
        """Return actions in current segment-ID order, even after a leaf is replaced."""
        actions = np.empty(len(self.leaf_nodes), dtype=int)
        for leaf in self.leaf_nodes:
            if leaf.action is None:
                raise RuntimeError("Logistic actions require a finalized Logistic tree.")
            actions[leaf.segment_id] = leaf.action
        return actions

    def _finalize_leaves(self):
        # The two newly-created leaves from the last split have value=None
        # (they were appended after the inner loop ran). Also handles M=1.
        for leaf in self.leaf_nodes:
            if leaf.value is None:
                leaf.value = self._leaf_value(leaf)

        # Assign segment IDs
        for seg_id, node in enumerate(self.leaf_nodes):
            node.segment_id = seg_id


    def copy(self):
        return copy.deepcopy(self)

    def assign(self, X: np.ndarray) -> np.ndarray:
        """
        Assign segment IDs to samples X by traversing the tree.
        Requires build() to have been called first.
        """
        if self.root is None:
            raise RuntimeError("Call build() before assign().")

        labels = np.empty(X.shape[0], dtype=int)
        for i, x_i in enumerate(X):
            node = self.root
            while not node.is_leaf:
                if x_i[node.split_feature] <= node.split_threshold:
                    node = node.left
                else:
                    node = node.right
            labels[i] = node.segment_id
        return labels

    # ======================================================================
    # Core: FindBestSplit
    # ======================================================================

    def _find_best_split(self, node: DASTNode):
        """
        Find the best admissible split for a leaf node.

        Returns
        -------
        split  : (feature, threshold, left_idx, right_idx) or None
        gain   : best gain achieved (-inf if no admissible split found)
        V_node : DR value of the node itself
        """
        indices = node.indices
        # Preserve the original search for inputs whose comparison or
        # reduction semantics differ from float64.
        if (self.action_method not in ("diff_in_means", "gamma", "logistic")
                or self.min_leaf_size < 1
                or any(a.dtype.kind not in "biu" and a.dtype != np.float64
                       for a in (self.x, self.y, self.gamma))
                or not all(np.isfinite(a[indices]).all() for a in (self.x, self.y, self.gamma))):
            return self._find_best_split_reference(node)

        parent = self._leaf_value(node)
        if len(indices) < 2 * self.K * self.min_leaf_size:
            return None, -np.inf, parent
        stats = SplitStats(self, indices, self._bins)

        def partition(candidate):
            j, t = candidate
            mask = self.x[indices, j] <= t
            return indices[mask], indices[~mask]

        def exact_gain(candidate):
            left, right = partition(candidate)
            a_left, a_right = stats.split_actions.get(candidate, (None, None))
            return (self._compute_node_value(left, a_left)
                    + self._compute_node_value(right, a_right) - parent)

        # Preserve the sequential tolerance rule: a secondary tie-break changes
        # the chosen cut, but NOT the gain used to compare subsequent cuts.
        best = -np.inf
        ties = []
        for j in range(self.x.shape[1]):
            for t, total in stats.candidates(j):
                gain = total - parent
                if ties and abs(abs(gain - best) - 1e-9) <= stats.gain_error:
                    best = exact_gain(ties[0])
                    gain = exact_gain((j, t))
                if gain > best + 1e-9:
                    best = gain
                    ties = [(j, t)]
                elif abs(gain - best) <= 1e-9:
                    ties.append((j, t))

        if not ties:
            return None, -np.inf, parent

        node.best_candidate_count = len(ties)
        finalists = variance_finalists(self.variance_x, indices, ties, stats.bins)

        def secondary_score(candidate):
            return self._tie_score(indices, *partition(candidate))

        winner = finalists[0] if len(finalists) == 1 else max(finalists, key=secondary_score)
        # Recompute the gain used for cross-leaf comparisons.
        # Re-evaluate the gain in input order to preserve even last-bit ties.
        # The variance winner can differ from the cut used for gain comparisons.
        node.split_actions = stats.split_actions.get(winner)
        return (*winner, *partition(winner)), exact_gain(ties[0]), parent

    def _find_best_split_reference(self, node: DASTNode):
        """Original exhaustive search, also used to verify prefix scoring."""
        indices = node.indices

        # Reuse cached value if available (avoids redundant computation)
        V_node = self._leaf_value(node)

        best_gain = -np.inf
        best_j, best_t = None, None
        best_left = None
        best_right = None
        best_score = -np.inf

        for j in range(self.x.shape[1]):
            for t in self.H[j]:
                left_idx = indices[self.x[indices, j] <= t]
                right_idx = indices[self.x[indices, j] > t]

                if not (self._check_leaf_constraints(left_idx) and
                        self._check_leaf_constraints(right_idx)):
                    continue

                V_left = self._compute_node_value(left_idx)
                V_right = self._compute_node_value(right_idx)
                gain = V_left + V_right - V_node
                if gain > best_gain + 1e-9:
                    # Strictly better gain
                    best_gain = gain
                    best_j, best_t = j, t
                    best_left, best_right = left_idx, right_idx
                    node.best_candidate_count = 1
                    best_score = self._tie_score(indices, left_idx, right_idx)

                elif abs(gain - best_gain) <= 1e-9:
                    node.best_candidate_count += 1
                    score = self._tie_score(indices, left_idx, right_idx)
                    if score > best_score:
                        best_j, best_t = j, t
                        best_left, best_right = left_idx, right_idx
                        best_score = score

        if best_j is None:
            return None, -np.inf, V_node

        return (best_j, best_t, best_left, best_right), best_gain, V_node

    # ======================================================================
    # Node value computation
    # ======================================================================

    # ======================================================================
    # Node action selection  (step 1 — decoupled from value evaluation)
    # ======================================================================

    def _node_scores(self, indices):
        key = ("scores", digest(indices))
        if key not in self._action_cache:
            self._action_cache[key] = _logistic_scores(
                self.action_x[indices], self.y[indices], self.D[indices], self.actions,
                self.logistic_action_c, self._design[indices],
            )
        return self._action_cache[key]

    def _choose_action(self, scores):
        return _logistic_action_from_scores(scores, self.actions, self.treatment_cost)

    def _get_node_action(self, indices: np.ndarray) -> int:
        """
        Choose the best action for a node — delegates to _action_for_subset
        so grow-phase and post-grow segment policy share a single implementation.
        """
        if self._action_cache is not None:
            key = digest(indices)
            if key in self._action_cache:
                return self._action_cache[key]
        action = _action_for_subset(
            self.action_x, self.y, self.D, self.gamma,
            indices, self.action_method, self.actions,
            self.treatment_cost, logistic_action_c=self.logistic_action_c,
            logistic_design=self._design,
        )
        if self._action_cache is not None:
            self._action_cache[key] = action
        return action

    # ======================================================================
    # Node value computation  (step 2 — given the chosen action)
    # ======================================================================

    def _compute_node_value(self, indices: np.ndarray, action=None) -> float:
        """
        ComputeNodeValue(L):

        Step 1 — choose best action via action_method:
            best_a = _get_node_action(L)

        Step 2 — evaluate V̂(L) using value_type_dast:
            hybrid : v̂_i = (y_i - c·𝟙[best_a≠ref])  if D_i == best_a
                           Γ_{i,best_a} - c·𝟙[best_a≠ref]  otherwise
            dr     : v̂_i = Γ_{i,best_a} - c·𝟙[best_a≠ref]  (all customers)

        V̂(L) = sum_{i∈L} v̂_i
        """
        if len(indices) == 0:
            return 0.0

        best_a = self._get_node_action(indices) if action is None else action

        y_L = self.y[indices]
        D_L = self.D[indices]
        Gamma_L = self.gamma[indices, :]

        mask_a = (D_L == best_a)
        ref = int(np.min(self.actions))
        gamma_best = gamma_with_action_cost(
            Gamma_L[:, best_a], best_a, self.treatment_cost,
            reference_action=ref,
        )
        if self.value_type_dast == 'hybrid':
            y_net = gamma_with_action_cost(
                y_L, best_a, self.treatment_cost, reference_action=ref,
            )
            v = np.where(mask_a, y_net, gamma_best)
        else:  # 'dr'
            v = gamma_best

        return float(v.sum())

    # ======================================================================
    # Variance utilities (tie-breaking)
    # ======================================================================

    def _tie_score(self, parent_idx, left_idx, right_idx) -> float:
        parent_var = self._compute_covariate_variance(parent_idx)
        left_var = self._compute_covariate_variance(left_idx)
        right_var = self._compute_covariate_variance(right_idx)

        n_parent = len(parent_idx)
        if n_parent == 0:
            return 0.0

        w_left = len(left_idx) / n_parent
        w_right = len(right_idx) / n_parent
        return parent_var - (w_left * left_var + w_right * right_var)

    def _compute_covariate_variance(self, indices) -> float:
        if len(indices) < 2:
            return 0.0
        return np.var(self.variance_x[indices], axis=0, ddof=1).sum()

    # ======================================================================
    # Leaf constraints
    # ======================================================================

    def _check_leaf_constraints(self, indices) -> bool:
        """
        StatisticallyAdmissible: every treatment must appear >= min_leaf_size times.
        """
        if len(indices) == 0:
            return False
        D_sub = self.D[indices]
        for a in range(self.K):
            if np.sum(D_sub == a) < self.min_leaf_size:
                return False
        return True

    # ======================================================================
    # Tree traversal utilities
    # ======================================================================

    def _get_leaf_nodes(self):
        """Return current leaf list (maintained in sync during build)."""
        return list(self.leaf_nodes)

    def _gather_nodes(self, node, condition):
        if node is None:
            return []
        res = [node] if condition(node) else []
        res += self._gather_nodes(node.left, condition)
        res += self._gather_nodes(node.right, condition)
        return res
