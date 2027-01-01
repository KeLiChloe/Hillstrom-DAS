# mst.py

import copy

import numpy as np
from scipy.special import xlogy
from sklearn.preprocessing import StandardScaler

from dast_prefix import FeatureBins
from segmentation_fit import fit_node_logistic, node_impurity, per_sample_loss
from shared_fits import cached


def _build_design_matrix(X: np.ndarray,
                         D: np.ndarray,
                         actions=None) -> np.ndarray:
    """
    构造线性回归的设计矩阵:
        y ~ 1 + X + D_terms

    多 action 版：
      - 若 actions is None 或 len(actions) <= 2：
            退化为旧版本，直接把 D 当作一个数值列：
                y ~ 1 + X + D
      - 若 actions 给出所有 K 个离散动作 (e.g. [0,1,2]):
            采用 reference coding:
                取 actions[0] 为基准，
                对 a in actions[1:] 做 one-hot 指示列：
                    I(D == a)
            y ~ 1 + X + I(D == a_2) + ... + I(D == a_K)

    Parameters
    ----------
    X : (n, d)
    D : (n,) 或 (n,1)，整数编码 actions
    actions : list/array of unique actions, e.g. [0,1,2]

    Returns
    -------
    design : (n, 1 + d + (#action_effect_cols))
    """
    if D.ndim == 2 and D.shape[1] == 1:
        D_vec = D.ravel()
    else:
        D_vec = D

    n, d = X.shape
    intercept = np.ones((n, 1), dtype=float)

    # 如果没给 actions，或者只有两类，退回到原来的单列 D 模型
    if actions is None or len(actions) <= 2:
        D_col = D_vec.reshape(-1, 1).astype(float)
        return np.hstack([intercept, X, D_col])

    # 多 action：reference + one-hot
    actions = np.array(actions, dtype=int)
    actions_sorted = np.sort(actions)
    base = actions_sorted[0]
    other_actions = actions_sorted[1:]

    dummy_cols = []
    for a in other_actions:
        dummy = (D_vec == a).astype(float).reshape(-1, 1)
        dummy_cols.append(dummy)

    if dummy_cols:
        D_block = np.hstack(dummy_cols)
    else:
        # 理论上不会发生（len(actions) > 2 时 other_actions 非空），保险起见
        D_block = np.empty((n, 0), dtype=float)

    return np.hstack([intercept, X, D_block])


def compute_residual_value(
    X: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    indices: np.ndarray,
    actions=None,
    *, design=None,
) -> float:
    """
    Node impurity after fitting y ~ 1 + X + D_terms (logistic deviance).
    MSTree stores node.value = -impurity (higher is better).
    """
    if len(indices) == 0:
        return 0.0
    if design is not None:
        return node_impurity(design[indices], y[indices], jitter=False)

    X_m = X[indices]
    y_m = y[indices]
    D_m = D[indices]
    X_design = _build_design_matrix(X_m, D_m, actions=actions)
    return node_impurity(X_design, y_m, jitter=False)


class MSTNode:
    def __init__(self, indices, depth=0):
        self.indices = indices       # np.ndarray of row indices
        self.depth = depth
        self.value = None            # value = -impurity (logistic deviance)

        # split info
        self.split_feature = None
        self.split_threshold = None
        self.left = None
        self.right = None
        self.is_leaf = True

        # after prune
        self.segment_id = None

    def prune(self):
        self.left = None
        self.right = None
        self.is_leaf = True


class MSTree:
    """
    MST segmentation tree.

    和 DASTree 一样的接口：
        - build()
        - prune_to_M(M)
        - assign(X)
    Binary y: logistic deviance. Node value = -impurity.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        D: np.ndarray,
        candidate_thresholds,
        min_leaf_size: int,
        max_depth: int,
        epsilon: float = 0.0,
        *, standardize_logistic: bool = False, split_loss: str = "logistic",
    ):
        """
        x : (N, d)
        y : (N,)
        D : (N,), 整数编码 0,1,...,K-1（多 action 友好）
        candidate_thresholds: dict[int -> 1D array] 或 list，和 DAST 一致
        """
        # Keep thresholds, assignment and pruning in the original feature space.
        # Fit once per training fold (or final pilot), never on validation rows.
        if split_loss not in ("logistic", "arm_bernoulli"):
            raise ValueError(f"Unknown MST split loss: {split_loss}")
        if split_loss == "arm_bernoulli" and not np.isin(y, (0, 1)).all():
            raise ValueError("Bernoulli MST requires binary outcomes")
        self.split_loss = split_loss
        self.x = x
        self.scaler = StandardScaler().fit(x) if standardize_logistic else None
        self.logistic_x = self.scaler.transform(x) if self.scaler is not None else x
        self.y = y
        self.D = D.astype(int)
        self.H = candidate_thresholds
        self.min_leaf_size = min_leaf_size
        self.max_depth = max_depth
        self.epsilon = epsilon

        # 全局的 action 集合（例如 Hillstrom: [0,1,2]）
        self.actions = np.unique(self.D)

        self.root: MSTNode | None = None
        self.leaf_nodes: list[MSTNode] = []

        # for pruning float compare
        self.tolerance_pruning = 1e-8

    # ======================================================
    # Public API
    # ======================================================
    def build(self, *, split_loss_cache=None):
        """Build a tree. A split cache may be shared across leaf sizes on identical data and thresholds."""
        def grow():
            self.leaf_nodes = []
            self._design = (_build_design_matrix(self.logistic_x, self.D, self.actions)
                            if self.split_loss == "logistic" else None)
            self._feature_bins = {}
            try:
                root = self._grow_node(np.arange(len(self.x)), depth=0,
                                       split_loss_cache=split_loss_cache)
                return root, self.leaf_nodes
            finally:
                del self._design, self._feature_bins

        # Cache only the unpruned topology. Pruning and actions use the current run.
        key = (self.x, self.logistic_x, self.y, self.D, self.H, self.min_leaf_size,
               self.max_depth, self.epsilon)
        if self.split_loss != "logistic":
            key = (*key, self.split_loss)
        self.root, self.leaf_nodes = cached("mst", key, grow)
    
    def copy(self):
        return copy.deepcopy(self)

    def at_depth(self, max_depth: int):
        """Copy only the topology through max_depth. Node indices and data are read-only."""
        if self.root is None or not 0 <= max_depth <= self.max_depth:
            raise ValueError("Requested depth must be within a built tree.")

        def truncate(node):
            new_node = copy.copy(node)
            if node.depth == max_depth:
                new_node.prune()
            elif not node.is_leaf:
                new_node.left = truncate(node.left)
                new_node.right = truncate(node.right)
            if new_node.is_leaf:
                new_node.segment_id = len(tree.leaf_nodes)
                tree.leaf_nodes.append(new_node)
            return new_node

        tree = copy.copy(self)
        tree.max_depth = max_depth
        tree.leaf_nodes = []
        tree.root = truncate(self.root)
        return tree

    def prune_to_M(self, M: int, *, legacy_variance_ties=False):
        """Keep the first eligible sibling pair on gain ties, in left-to-right order."""
        if self.root is None:
            raise RuntimeError("Call build() before prune_to_M().")

        current_leaves = self._get_leaf_nodes()

        # 如果一开始叶子少于 M，就直接返回（和你现在 DAST 版本一致的宽松做法）
        if len(current_leaves) <= M:
            print(
                f"Warning: current leaf count {len(current_leaves)} <= target M={M}. "
                "No pruning performed."
            )
            self.leaf_nodes = current_leaves
            for seg_id, node in enumerate(self.leaf_nodes):
                node.segment_id = seg_id
            return

        while len(current_leaves) > M:
            prunable_nodes = self._get_internal_nodes_with_leaf_children()
            if not prunable_nodes:
                break

            best_node = None
            best_gain = -np.inf
            for node in prunable_nodes:
                gain = self._compute_pruning_gain(node)
                if gain > best_gain + self.tolerance_pruning:
                    best_gain = gain
                    best_node = node
                elif (legacy_variance_ties and best_node is not None
                      and abs(gain - best_gain) <= self.tolerance_pruning
                      and self._compute_variance_after_pruning(node)
                      < self._compute_variance_after_pruning(best_node)):
                    best_node = node

            if best_node is None:
                break

            best_node.prune()
            current_leaves = self._get_leaf_nodes()

        self.leaf_nodes = current_leaves
        for seg_id, node in enumerate(self.leaf_nodes):
            node.segment_id = seg_id

    def assign(self, X: np.ndarray) -> np.ndarray:
        """
        和 DASTree.assign 一样：对任意 X 返回 segment_id。
        """
        if self.root is None:
            raise RuntimeError("Call build() before assign().")

        labels = np.empty(X.shape[0], dtype=int)
        for i, x_i in enumerate(X):
            node = self.root
            while not node.is_leaf:
                j = node.split_feature
                t = node.split_threshold
                if x_i[j] <= t:
                    node = node.left
                else:
                    node = node.right
            labels[i] = node.segment_id
        return labels

    def validation_log_loss_sum(self, X, D, y) -> float:
        """Score held-out observations using probabilities fitted on training leaves."""
        labels = self.assign(X)
        if self.split_loss == "arm_bernoulli":
            probabilities = np.empty(len(y))
            for leaf in self.leaf_nodes:
                for arm in self.actions:
                    mask = (labels == leaf.segment_id) & (D == arm)
                    if mask.any():
                        train = leaf.indices[self.D[leaf.indices] == arm]
                        probabilities[mask] = self.y[train].mean() if len(train) else 0.5
            if not np.isin(D, self.actions).all():
                raise ValueError("Validation contains an unknown treatment arm")
            return float(0.5 * per_sample_loss(y, probabilities).sum())
        X_logistic = self.scaler.transform(X) if self.scaler is not None else X
        probabilities = np.full(len(y), 0.5)
        for leaf in self.leaf_nodes:
            mask = labels == leaf.segment_id
            train = leaf.indices
            y_train = self.y[train]
            if not np.any(mask) or np.unique(y_train).size < 2:
                # The split criterion also uses the loss at p=0.5 for pure leaves.
                continue
            train_design = _build_design_matrix(self.logistic_x[train], self.D[train], self.actions)
            val_design = _build_design_matrix(X_logistic[mask], D[mask], self.actions)
            try:
                model = fit_node_logistic(train_design, y_train)
                probabilities[mask] = model.predict_proba(val_design)[:, 1]
            except (ValueError, np.linalg.LinAlgError):
                continue
        # per_sample_loss returns twice the negative log likelihood.
        return float(0.5 * per_sample_loss(y, probabilities).sum())

    # ======================================================
    # Growing
    # ======================================================
    def _grow_node(self, indices: np.ndarray, depth: int, value=None, *, split_loss_cache=None) -> MSTNode:
        node = MSTNode(indices=indices, depth=depth)

        def loss(rows):
            return compute_residual_value(self.logistic_x, self.y, self.D, rows,
                                          actions=self.actions, design=self._design)

        if value is not None:
            node.value = value
        elif self.split_loss == "arm_bernoulli":
            arms = self.D[indices, None] == self.actions
            successes = (arms & (self.y[indices, None] == 1)).sum(axis=0)
            node.value = -self._bernoulli_deviance(successes, arms.sum(axis=0))
        else:
            node.value = -loss(indices)

        if depth == self.max_depth:
            self.leaf_nodes.append(node)
            return node

        if self.split_loss == "arm_bernoulli":
            best_split, best_gain = self._best_bernoulli_split(indices, node.value)
        else:
            best_split, best_gain = self._best_logistic_split(indices, node.value, loss, split_loss_cache)

        # gain 太小可以用 epsilon 阈值截断（可选）
        if best_split is None or best_gain <= self.epsilon:
            self.leaf_nodes.append(node)
            return node

        # 执行 split
        node.is_leaf = False
        feature, threshold, left_idx, right_idx, left_val, right_val = best_split
        node.split_feature = feature
        node.split_threshold = threshold
        node.left = self._grow_node(left_idx, depth + 1, left_val, split_loss_cache=split_loss_cache)
        node.right = self._grow_node(right_idx, depth + 1, right_val, split_loss_cache=split_loss_cache)

        return node

    def _best_logistic_split(self, indices, parent_value, loss, split_loss_cache):
        best_gain = -np.inf
        best_split = None
        # A node is identified by its ordered training rows within this fold.
        split_losses = None if split_loss_cache is None else split_loss_cache.setdefault(indices.tobytes(), {})

        d = self.x.shape[1]

        treatment = self.D[indices]
        for j in range(d):
            thresholds = self.H[j]
            feature_values = self.x[indices, j]
            cuts = self._admissible_cuts(feature_values, thresholds, treatment)
            for t, checked in cuts:
                left_idx = indices[feature_values <= t]
                right_idx = indices[feature_values > t]

                if not checked and not (self._check_leaf_constraints(left_idx) and
                                        self._check_leaf_constraints(right_idx)):
                    continue

                key = (j, t)
                losses = split_losses.get(key) if split_losses is not None else None
                if losses is None:
                    losses = (loss(left_idx), loss(right_idx))
                    if split_losses is not None:
                        split_losses[key] = losses
                left_imp, right_imp = losses

                left_val = -left_imp
                right_val = -right_imp

                gain = left_val + right_val - parent_value  # “价值增量”

                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_split = (j, t, left_idx, right_idx, left_val, right_val)
        return best_split, best_gain

    @staticmethod
    def _bernoulli_deviance(successes, counts):
        # Match the existing MST scale of twice the negative log likelihood.
        rates = np.divide(successes, counts, out=np.zeros_like(successes, dtype=float), where=counts > 0)
        return -2 * (xlogy(successes, rates) + xlogy(counts - successes, 1 - rates)).sum(axis=-1)

    def _best_bernoulli_split(self, indices, parent_value):
        arms = self.D[indices, None] == self.actions
        observed = arms & (self.y[indices, None] == 1)
        counts, successes = arms.sum(axis=0), observed.sum(axis=0)
        best_gain, winner = -np.inf, None
        for feature in range(self.x.shape[1]):
            if feature not in self._feature_bins:
                self._feature_bins[feature] = FeatureBins(self.x[:, feature], self.H[feature])
            bins = self._feature_bins[feature]
            ids = bins.ids[indices]
            left = bins.counts(ids, arms)[:-1]
            right = counts - left
            valid = (np.minimum(left, right) >= self.min_leaf_size).all(axis=1)
            if not valid.any():
                continue
            left_y = bins.counts(ids, observed)[:-1]
            left_value = -self._bernoulli_deviance(left_y, left)
            right_value = -self._bernoulli_deviance(successes - left_y, right)
            gains = left_value + right_value - parent_value
            for threshold, pos in zip(bins.thresholds, bins.positions):
                if valid[pos] and gains[pos] > best_gain + 1e-12:
                    best_gain = gains[pos]
                    winner = (feature, threshold, pos, left_value[pos], right_value[pos])
        if winner is None:
            return None, best_gain
        feature, threshold, pos, left_value, right_value = winner
        mask = self._feature_bins[feature].ids[indices] <= pos
        return (feature, threshold, indices[mask], indices[~mask], left_value, right_value), best_gain

    # ======================================================
    # Helpers: variance / constraints / pruning
    # ======================================================
    def _admissible_cuts(self, values, thresholds, treatment):
        """Check arm counts before slicing. Preserve the first threshold of each partition."""
        grid = np.asarray(thresholds)
        if (values.dtype != np.float64 or grid.dtype.kind not in "iuf"
                or not np.isfinite(values).all() or not np.isfinite(grid).all()
                or self.min_leaf_size < 1):
            for t in thresholds:
                yield t, False
            return
        valid = np.ones(len(grid), dtype=bool)
        sizes = np.zeros(len(grid), dtype=np.intp)
        for arm in self.actions:
            ordered = np.sort(values[treatment == arm])
            counts = np.searchsorted(ordered, grid, side="right")
            valid &= (counts >= self.min_leaf_size) & (len(ordered) - counts >= self.min_leaf_size)
            sizes += counts
        # Sets for one feature are nested. Equal sizes imply identical ordered children.
        seen = set()
        for t, ok, size in zip(thresholds, valid, sizes):
            if ok and size not in seen:
                seen.add(size)
                yield t, True

    def _check_leaf_constraints(self, indices) -> bool:
        """
        StatisticallyAdmissible: leaf 内“每个动作”至少 min_leaf_size 个样本。

        二元时退化为 D==0 和 D==1 各自不少于 min_leaf_size。
        多 action 时，对 self.actions 中的每个 a 都检查。
        """
        if len(indices) == 0:
            return False

        D_sub = self.D[indices]
        for a in self.actions:
            if np.sum(D_sub == a) < self.min_leaf_size:
                return False
        return True

    def _compute_covariate_variance(self, indices) -> float:
        if len(indices) < 2:
            return 0.0
        return np.var(self.x[indices], axis=0, ddof=1).sum()

    def _compute_variance_after_pruning(self, node) -> float:
        """
        用在 prune 阶段的 tie-breaking：
        计算把两个叶子 merge 成 parent 后，X 的方差增加量。
        """
        if node.left is None or node.right is None:
            return np.inf

        merged_indices = node.indices
        left_indices = node.left.indices
        right_indices = node.right.indices

        merged_var = self._compute_covariate_variance(merged_indices)
        left_var = self._compute_covariate_variance(left_indices)
        right_var = self._compute_covariate_variance(right_indices)

        n_total = len(merged_indices)
        if n_total == 0:
            return np.inf

        n_left = len(left_indices)
        n_right = len(right_indices)
        weighted_before = (n_left * left_var + n_right * right_var) / n_total

        return merged_var - weighted_before

    def _compute_pruning_gain(self, node) -> float:
        """
        pruning gain = parent_value - (left_value + right_value)

        这里 value = -SSE:
          - 如果 split 很好（S_parent >> S_L+S_R），则 parent_value 远小于
            left_value+right_value，gain 很负（不想 prune）
          - 如果 split 很差（S_parent <= S_L+S_R），则 gain >=0（优先 prune）
        prune_to_M 里会选 gain 最大的节点去剪枝。
        """
        if node.left is None or node.right is None:
            return -np.inf

        parent_val = node.value
        left_val = node.left.value
        right_val = node.right.value
        return parent_val - (left_val + right_val)

    # ======================================================
    # Tree traversal utilities
    # ======================================================
    def _get_leaf_nodes(self):
        return self._gather_nodes(self.root, lambda n: n.is_leaf)

    def _get_internal_nodes_with_leaf_children(self):
        def cond(n: MSTNode):
            return (
                (not n.is_leaf) and
                (n.left is not None) and
                (n.right is not None) and
                n.left.is_leaf and
                n.right.is_leaf
            )
        return self._gather_nodes(self.root, cond)

    def _gather_nodes(self, node, condition):
        if node is None:
            return []
        res = [node] if condition(node) else []
        res += self._gather_nodes(node.left, condition)
        res += self._gather_nodes(node.right, condition)
        return res
