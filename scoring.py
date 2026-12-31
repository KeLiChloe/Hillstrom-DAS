import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances_chunked
from sklearn.preprocessing import LabelEncoder

try:
    from sklearn.metrics.cluster._unsupervised import _silhouette_reduce
except ImportError:  # Older sklearn versions can still score candidates independently.
    _silhouette_reduce = None

from estimation import _reference_action, gamma_with_action_cost


def kmeans_silhouette_score(seg_model, X_pilot):
    """
    KMeans segmentation scoring using Silhouette Score.

    Parameters
    ----------
    seg_model : KMeansSeg
        已经调用 seg_model.fit(X_pilot) 的 KMeans segmentation 模型
    X_pilot : np.ndarray
        Feature matrix for pilot dataset  

    Returns
    -------
    float
        Silhouette Score (越大越好)
    """
    labels = seg_model.assign(X_pilot)
    if not 2 <= len(np.unique(labels)) < len(labels):
        return -np.inf
    return silhouette_score(seg_model.transform(X_pilot), labels)


def kmeans_silhouette_scores(X, labelings):
    """Score multiple partitions of the same transformed pilot in one distance pass."""
    scores = [-np.inf] * len(labelings)
    partitions = []
    for i, labels in enumerate(labelings):
        codes = LabelEncoder().fit_transform(labels)
        counts = np.bincount(codes)
        if 2 <= len(counts) < len(codes):
            partitions.append((i, codes, counts, []))

    if _silhouette_reduce is None or len(partitions) < 2:
        for i, codes, _, _ in partitions:
            scores[i] = silhouette_score(X, codes)
        return scores

    def reduce_chunk(distances, start):
        for _, codes, counts, chunks in partitions:
            chunks.append(_silhouette_reduce(
                distances, start, labels=codes, label_freqs=counts,
            ))

    # Keep sklearn's original chunk boundaries. Only the two reduced vectors
    # per partition survive each chunk, never the pairwise distance matrix.
    for _ in pairwise_distances_chunked(X, reduce_func=reduce_chunk):
        pass

    for i, codes, counts, chunks in partitions:
        # Match silhouette_samples: in-place division preserves float32 rounding.
        intra, inter = (np.concatenate(parts) for parts in zip(*chunks))
        with np.errstate(divide="ignore", invalid="ignore"):
            intra /= (counts - 1).take(codes, mode="clip")
            samples = inter - intra
            samples /= np.maximum(intra, inter)
        scores[i] = float(np.mean(np.nan_to_num(samples)))
    return scores


def dams_score(
    seg_model,
    X_val,
    D_val,
    y_val,
    Gamma_val,
    action,
    value_type_dams,
    treatment_cost: float = 0.0,
    *, validation_labels=None,
):
    """
    Decision-Aware Model Selection 的 scoring 函数（Algorithm 3），
    K-action 通用版本。

    参数
    ----
    seg_model : segmentation 模型（在 train_seg 上已经 fit 好）
                需要有 .assign(X) 方法
    X_val : np.ndarray, shape (N_val, d)
        validation 特征
    D_val : np.ndarray, shape (N_val,)
        validation 实际动作（已经编码为 0..K-1 的整数）
    y_val : np.ndarray, shape (N_val,)
        validation 实际 outcome
    Gamma_val : np.ndarray, shape (N_val, K)
        对每个样本 i 和每个动作 a 的 DR 估计 Γ_{i,a}
        —— 例如由 prepare_pilot_impl 产生的 Gamma_pilot 再划分出的 val 部分
    action : np.ndarray, shape (M,)
        每个 segment m 的动作 a_m（整数 0..K-1），在 train_seg 阶段学好

    返回
    ----
    float
        DAMS 的 validation score（平均 policy value）
    """
    treatment_cost = float(treatment_cost)
    X_val = np.asarray(X_val)
    D_val = np.asarray(D_val).astype(int)
    y_val = np.asarray(y_val, dtype=float)
    Gamma_val = np.asarray(Gamma_val, dtype=float)
    action = np.asarray(action, dtype=int)

    # 1) segmentation: assign each i to segment m
    labels = seg_model.assign(X_val) if validation_labels is None else validation_labels

    a_i = action[labels].astype(int)        # π^{C_M}(i)，shape (N_val,)

    v_hat = np.empty_like(y_val, dtype=float)

    mask_match = (D_val == a_i)
    mask_mismatch = ~mask_match
    ref = _reference_action(np.arange(Gamma_val.shape[1], dtype=int))

    if value_type_dams == "hybrid":
        y_net = gamma_with_action_cost(
            y_val, a_i, treatment_cost, reference_action=ref,
        )
        v_hat[mask_match] = y_net[mask_match]
        idx_mismatch = np.where(mask_mismatch)[0]
        v_hat[idx_mismatch] = gamma_with_action_cost(
            Gamma_val[idx_mismatch, a_i[idx_mismatch]],
            a_i[idx_mismatch],
            treatment_cost,
            reference_action=ref,
        )
    elif value_type_dams == "dr":
        N = X_val.shape[0]
        v_hat = gamma_with_action_cost(
            Gamma_val[np.arange(N), a_i],
            a_i,
            treatment_cost,
            reference_action=ref,
        )
    else:
        raise ValueError(
            f"Unknown value_type_dams='{value_type_dams}'. Expected 'hybrid' or 'dr'."
        )
    return float(v_hat.mean())
