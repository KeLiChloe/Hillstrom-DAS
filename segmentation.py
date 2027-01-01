# segmentation.py
from time import perf_counter
from functools import wraps
from inspect import signature

import shared_fits

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, train_test_split
from scoring import dams_score, kmeans_silhouette_scores
from dast import DASTree
from estimation import DEFAULT_LOGISTIC_ACTION_C, estimate_segment_policy
from clr import CLRSeg, clr_bic_score, prepare_clr_features
from mst import MSTree

DEFAULT_M_CANDIDATES = tuple(range(1, 9))
DAMS_TIE_BREAK = "smaller"
DAMS_MU_PROTOCOL = "fold_training_only"



def add_dams_inner_crossfit_argument(parser):
    def fold_count(value):
        n = int(value)
        if n < 2:
            raise ValueError("DAMS inner cross-fitting requires at least two folds.")
        return n

    parser.add_argument("--dams-inner-crossfit-folds", type=fold_count, metavar="K",
                        help="Cross-fit μ inside each DAMS training fold (off by default).")


class BaseSegmentation:
    """Base class for segmentation methods."""
    def fit(self, X, *args, **kwargs):
        raise NotImplementedError

    def assign(self, X):
        raise NotImplementedError


class _ScaledCluster(BaseSegmentation):
    """Fit on pilot rows or one DAMS training fold. Callers pass raw X."""

    def _fit_features(self, X, standardize):
        self.scaler = StandardScaler().fit(X) if standardize else None
        return self.transform(X)

    def transform(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X


class KMeansSeg(_ScaledCluster):
    """K-Means based segmentation."""
    def __init__(self, n_segments, random_state=0):
        self.k = n_segments
        self.random_state = random_state
        self.model = None

    def fit(self, X, *args, standardize=True, **kwargs):
        X = self._fit_features(X, standardize)
        self.model = KMeans(
            n_clusters=self.k,
            n_init=5,
            random_state=self.random_state
        ).fit(X)
        return self

    def assign(self, X):
        if self.model is None:
            raise RuntimeError("KMeansSeg: call fit() first")
        return self.model.predict(self.transform(X))


class GMMSeg(_ScaledCluster):
    """Gaussian Mixture Model based segmentation."""
    def __init__(self, n_segments, covariance_type="full", random_state=0):
        self.k = n_segments
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.model = None

    def fit(self, X, *args, standardize=True, **kwargs):
        X = self._fit_features(X, standardize)
        self.model = GaussianMixture(
            n_components=self.k,
            covariance_type=self.covariance_type,
            random_state=self.random_state,
            n_init=5
        )
        self.model.fit(X)
        return self

    def assign(self, X):
        if self.model is None:
            raise RuntimeError("GMMSeg: call fit() first")
        return self.model.predict(self.transform(X))

    def bic(self, X):
        """Convenience wrapper for BIC on given data."""
        if self.model is None:
            raise RuntimeError("GMMSeg: call fit() before bic()")
        return self.model.bic(self.transform(X))





# =========================================================
# 2. KMeans segmentation + K 选择
# =========================================================
def _pilot_features(X, standardize):
    if not standardize:
        return X, None, 0.0
    started = perf_counter()
    scaler = StandardScaler().fit(X)
    transformed = scaler.transform(X)
    return transformed, scaler, perf_counter() - started


def _share_pilot(kind):
    """Preserve object identity between the winner and the DAMS candidate map."""
    def decorate(fit):
        parameters = signature(fit)

        @wraps(fit)
        def select(*args, full_fits=None, **kwargs):
            if not shared_fits.enabled() or (kind == "clr" and full_fits is None):
                return fit(*args, full_fits=full_fits, **kwargs)
            bound = parameters.bind(*args, full_fits=full_fits, **kwargs)
            bound.apply_defaults()
            options = bound.arguments
            if not isinstance(options["random_state"], (int, np.integer)):
                return fit(*args, full_fits=full_fits, **kwargs)
            options["M_candidates"] = tuple(options["M_candidates"])
            options.pop("full_fits")

            def build():
                models = {} if full_fits is not None else None
                return fit(**options, full_fits=models), models

            result, models = shared_fits.cached(
                kind + "-pilot", (*options.values(), full_fits is not None), build,
            )
            if full_fits is not None:
                full_fits.update(models)
            return result
        return select
    return decorate


@_share_pilot("kmeans")
def run_kmeans_segmentation(X_pilot, M_candidates, random_state, *, standardize=True, full_fits=None):
    print("\n" + "=" * 60)
    print("KMeans - selecting optimal K")
    print("=" * 60)

    features, scaler, scale_seconds = _pilot_features(X_pilot, standardize)
    models, labelings = [], []
    for M in M_candidates:
        seg = KMeansSeg(M, random_state=random_state)
        fit_started = perf_counter()
        seg.fit(features, standardize=False)
        fit_seconds = perf_counter() - fit_started
        labelings.append(seg.assign(features))
        seg.scaler = scaler  # Future assignments, including DAMS, receive raw rows.
        models.append(seg)
        if full_fits is not None:
            seg.pilot_fit_seconds = fit_seconds + scale_seconds
            full_fits[M] = seg
    scores = kmeans_silhouette_scores(features, labelings)
    best = max(range(len(models)), key=scores.__getitem__)  # First candidate wins ties.
    return models[best], labelings[best], models[best].k

def _prepare_dams_kfold(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    *,
    n_folds: int,
    M_candidates=None,
    dams_folds,
):
    """Validate pilot arrays and externally prepared fold-specific DR scores."""
    X_pilot = np.asarray(X_pilot)
    D_pilot = np.asarray(D_pilot).astype(int)
    y_pilot = np.asarray(y_pilot, dtype=float)
    Gamma_pilot = np.asarray(Gamma_pilot, dtype=float)

    n_pilot = X_pilot.shape[0]
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}.")
    if n_folds >= 2 and n_pilot < n_folds:
        raise ValueError(
            f"Cannot run {n_folds}-fold DAMS with only {n_pilot} pilot samples."
        )
    if D_pilot.shape[0] != n_pilot or y_pilot.shape[0] != n_pilot:
        raise ValueError("X_pilot, D_pilot, y_pilot must have the same length.")
    if Gamma_pilot.shape[0] != n_pilot:
        raise ValueError(
            f"Gamma_pilot length {Gamma_pilot.shape[0]} != n_pilot {n_pilot}."
        )
    if M_candidates is not None and len(list(M_candidates)) == 0:
        raise ValueError("M_candidates must be non-empty.")

    if dams_folds is None:
        raise ValueError("DAMS requires DR scores fit separately within each training fold.")
    if len(dams_folds) != n_folds:
        raise ValueError("Prepared DAMS scores do not match the requested fold count.")
    return X_pilot, D_pilot, y_pilot, Gamma_pilot, dams_folds


def _dams_splits(X, n_folds, cv_random_state, heldout_test_frac=0.3):
    if not 1 <= n_folds <= len(X):
        raise ValueError(f"DAMS fold count must be between 1 and {len(X)}.")
    if n_folds == 1:
        return [train_test_split(np.arange(len(X)), test_size=heldout_test_frac,
                                 random_state=cv_random_state)]
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=cv_random_state).split(X))


def prepare_dams_fold_scores(X, D, y, mu_model_type, mu_hparams, *, n_folds,
                            cv_random_state=0, inner_crossfit_folds=None, target=None):
    """Fit nuisance models using only the training rows of each DAMS fold.

    Return tuples of training indices, validation indices, and their DR scores.
    The same tuples can be reused across candidates and algorithm groups.
    """
    from data_utils import _crossfit_pilot_mu
    from evaluation import compute_dr_gamma_matrix
    from outcome_model import fit_mu_models

    X, D, y = np.asarray(X), np.asarray(D, dtype=int), np.asarray(y, dtype=float)
    actions = np.unique(D)
    if not np.array_equal(actions, np.arange(len(actions))):
        raise ValueError("DAMS requires consecutive action IDs starting at 0.")
    folds = []
    for fold, (train, val) in enumerate(_dams_splits(X, n_folds, cv_random_state), 1):
        xt, dt, yt = X[train], D[train], y[train]
        if not np.array_equal(np.unique(dt), actions):
            raise ValueError(f"DAMS training fold {fold} is missing a treatment arm.")
        propensity = np.bincount(dt, minlength=len(actions)) / len(dt)
        models = fit_mu_models(xt, dt, yt, mu_model_type, mu_hparams=mu_hparams, target=target)
        gamma_val = compute_dr_gamma_matrix(X[val], D[val], y[val], models, propensities=propensity)
        if inner_crossfit_folds is None:
            gamma_train = compute_dr_gamma_matrix(xt, dt, yt, models, propensities=propensity)
        else:
            mu_oof = _crossfit_pilot_mu(xt, dt, yt, actions, mu_model_type,
                                         mu_hparams, inner_crossfit_folds, target=target)
            observed = dt[:, None] == actions
            gamma_train = mu_oof + (observed / propensity) * (yt[:, None] - mu_oof)
        folds.append((train, val, gamma_train, gamma_val))
    return folds


def _dams_cv_label(n_folds: int) -> str:
    return "heldout" if n_folds == 1 else f"{n_folds}-fold"


def _is_better_dams_candidate(M, score, best_M, best_score):
    """Prefer higher validation scores and fewer segments on an exact tie."""
    return score > best_score or (
        score == best_score and (best_M is None or M < best_M)
    )


def _select_cluster_M(
    kind, X, D, y, folds, candidates, random_state, action_method, value_type, cost,
    *, standardize, covariance_type="full", seeded=True, standardize_logistic=False, clr_options=None,
):
    """Reuse fold data only when each fit has an independent, reproducible seed."""
    candidates = tuple(candidates)
    scores = [[] for _ in candidates]
    indices = range(len(candidates))
    if seeded and isinstance(random_state, (int, np.integer)):
        batches = ((fold, indices) for fold in folds)
    else:
        # Legacy CLR and mutable RNGs consume random draws in candidate-major order.
        batches = ((fold, (i,)) for i in indices for fold in folds)

    for (tr, va, gamma_tr, gamma_va), batch in batches:
        X_tr, D_tr, y_tr = X[tr], D[tr], y[tr]
        X_va, D_va, y_va = X[va], D[va], y[va]
        if standardize:
            scaler = StandardScaler().fit(X_tr)
            X_tr = scaler.transform(X_tr)
            X_va = scaler.transform(X_va)
        if kind == "clr":
            prepared = prepare_clr_features(
                X_tr, D_tr, standardize=False,
                standardize_logistic=standardize_logistic and not standardize,
            )
        def fit_candidate(i):
            M = candidates[i]
            if kind == "clr":
                seg = CLRSeg(M, random_state=random_state, **(clr_options or {}))
                seg.fit(X_tr, D_tr, y_tr, seeded=seeded, prepared=prepared)
            elif kind == "gmm":
                seg = GMMSeg(M, covariance_type=covariance_type, random_state=random_state)
                seg.fit(X_tr, standardize=False)
            elif kind == "kmeans":
                seg = KMeansSeg(M, random_state=random_state)
                seg.fit(X_tr, standardize=False)
            else:
                raise ValueError(f"Unknown cluster model: {kind}")
            return seg

        def assignments():
            # Store compact training/validation predictions, never forests or Gamma.
            predictions = {}
            for i in batch:
                seg = fit_candidate(i)
                dtype = np.min_scalar_type(int(candidates[i]))
                predictions[i] = (seg.assign(X_tr).astype(dtype), seg.assign(X_va).astype(dtype))
            return predictions

        labels = None
        if shared_fits.enabled() and seeded and isinstance(random_state, (int, np.integer)):
            labels = shared_fits.cached(
                kind + "-fold",
                (X_tr, D_tr, y_tr, X_va, tr, va, candidates, random_state,
                 covariance_type, standardize, standardize_logistic, clr_options), assignments,
            )
        for i in batch:
            if labels is None:
                seg = fit_candidate(i)
                train_labels, val_labels = seg.assign(X_tr), None
            else:
                seg = None
                train_labels, val_labels = labels[i]
            action_X = X_tr
            if kind == "clr" and prepared.logistic_design is not None and action_method == "logistic":
                action_X = prepared.scaler.transform(X_tr)
            action = estimate_segment_policy(
                action_X, y_tr, D_tr, train_labels, method=action_method,
                Gamma=gamma_tr, treatment_cost=cost,
            )
            scores[i].append(dams_score(
                seg_model=seg, X_val=X_va, D_val=D_va, y_val=y_va, Gamma_val=gamma_va,
                validation_labels=val_labels,
                action=action, value_type_dams=value_type, treatment_cost=cost,
            ))

    best_M, best_score = None, -np.inf
    for M, fold_scores in zip(candidates, scores):
        score = float(np.mean(fold_scores))
        print(f"  M={M}: mean DAMS={score:.6f} (folds={[f'{s:.6f}' for s in fold_scores]})")
        if _is_better_dams_candidate(M, score, best_M, best_score):
            best_M, best_score = M, score
    return best_M, best_score


def run_kmeans_dams_segmentation(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    random_state,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *, dams_folds, standardize=True, full_fits=None,
):
    print("\n" + "=" * 60)
    print("KMeans_DAMS - selecting optimal K via K-fold DAMS")
    print("=" * 60)

    X_pilot, D_pilot, y_pilot, Gamma_pilot, fold_splits = _prepare_dams_kfold(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        n_folds=n_folds,
        M_candidates=M_candidates,
        dams_folds=dams_folds,
    )

    best_M, best_score = _select_cluster_M(
        "kmeans", X_pilot, D_pilot, y_pilot, fold_splits, M_candidates, random_state,
        action_method, value_type_dams, treatment_cost, standardize=standardize,
    )

    print(
        f"\n✓ KMeans_DAMS: selected M = {best_M} with "
        f"{n_folds}-fold mean DAMS-score = {best_score:.6f}\n"
    )

    final_seg = full_fits.get(best_M) if full_fits is not None else None
    if final_seg is None:
        final_seg = KMeansSeg(best_M, random_state=random_state)
        final_seg.fit(X_pilot, standardize=standardize)
    seg_labels_pilot = final_seg.assign(X_pilot)

    return final_seg, seg_labels_pilot, best_M


# =========================================================
# 3. GMM segmentation + BIC 选 K
# =========================================================
@_share_pilot("gmm")
def run_gmm_segmentation(X_pilot, M_candidates, random_state, *, covariance_type="full", full_fits=None, standardize=True):
    print("\n" + "=" * 60)
    print("GMM - selecting optimal M via BIC")
    print("=" * 60)

    best_M = None
    best_bic = np.inf
    best_seg = None
    features, scaler, scale_seconds = _pilot_features(X_pilot, standardize)

    for M in M_candidates:
        seg = GMMSeg(M, covariance_type=covariance_type, random_state=random_state)
        fit_started = perf_counter()
        seg.fit(features, standardize=False)
        fit_seconds = perf_counter() - fit_started
        bic = seg.bic(features)
        seg.scaler = scaler
        if full_fits is not None:
            seg.pilot_fit_seconds = fit_seconds + scale_seconds
            full_fits[M] = seg

        if bic < best_bic:
            best_bic = bic
            best_M = M
            best_seg = seg

    seg_labels_pilot = best_seg.model.predict(features)
    return best_seg, seg_labels_pilot, best_M


def run_gmm_dams_segmentation(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    random_state,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *, covariance_type="full", full_fits=None,
    dams_folds, standardize=True,
):
    print("\n" + "=" * 60)
    print("GMM_DAMS - selecting optimal K via K-fold DAMS")
    print("=" * 60)

    X_pilot, D_pilot, y_pilot, Gamma_pilot, fold_splits = _prepare_dams_kfold(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        n_folds=n_folds,
        M_candidates=M_candidates,
        dams_folds=dams_folds,
    )

    best_M, best_score = _select_cluster_M(
        "gmm", X_pilot, D_pilot, y_pilot, fold_splits, M_candidates, random_state,
        action_method, value_type_dams, treatment_cost, standardize=standardize, covariance_type=covariance_type,
    )

    print(
        f"\n✓ GMM_DAMS: selected M = {best_M} with "
        f"{n_folds}-fold mean DAMS-score = {best_score:.6f}\n"
    )

    final_seg = full_fits.get(best_M) if full_fits is not None else None
    if final_seg is None:
        final_seg = GMMSeg(best_M, covariance_type=covariance_type, random_state=random_state)
        final_seg.fit(X_pilot, standardize=standardize)
    seg_labels_pilot = final_seg.assign(X_pilot)

    return final_seg, seg_labels_pilot, best_M


# =========================================================
# 4. DAST + DAMS（M selection）
# =========================================================
def dast_candidate_thresholds(X_pilot, bins: int = 200) -> dict:
    """Midpoint thresholds per feature for DAST splitting."""
    d_full = X_pilot.shape[1]
    H_full = {}
    for j in range(d_full):
        col = X_pilot[:, j]
        unique_values = np.unique(col)
        if len(unique_values) > bins + 1:
            qs = np.linspace(0, 1, num=bins + 1)
            grid = np.unique(np.quantile(col, qs))
        else:
            grid = unique_values
        if len(grid) > 1:
            H_full[j] = (grid[:-1] + grid[1:]) / 2.0
        else:
            H_full[j] = grid
    print(f"Candidate thresholds computed for {d_full} features.")
    return H_full


def select_dast_M_via_dams(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    min_leaf_size,
    value_type_dast,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    standardize_logistic: bool = False,
    standardize_variance: bool = False,
    fold_tie_stats: list | None = None,
    dams_folds,
):
    """
    Pick M by K-fold DAMS on the full pilot set.

    Grow one best-first tree per training fold, scoring each candidate M
    on the corresponding held-out fold. On ties, prefer the smaller M.
    Use training-only thresholds for fold scores. H_full is for the final refit.
    """
    M_candidates = tuple(M_candidates)
    X_pilot, D_pilot, y_pilot, Gamma_pilot, fold_splits = _prepare_dams_kfold(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        n_folds=n_folds,
        M_candidates=M_candidates,
        dams_folds=dams_folds,
    )

    H_full = dast_candidate_thresholds(X_pilot)

    best_M = None
    best_score = -np.inf

    print(
        f"\nTesting M candidates with {n_folds}-fold DAMS: {list(M_candidates)}"
    )
    scores_by_M = {M: [] for M in M_candidates}
    leaves_by_M = {M: [] for M in M_candidates}
    for tr_idx, va_idx, Gamma_tr, Gamma_val in fold_splits:
        X_tr = X_pilot[tr_idx]
        D_tr = D_pilot[tr_idx]
        y_tr = y_pilot[tr_idx]

        X_va = X_pilot[va_idx]
        D_va = D_pilot[va_idx]
        y_va = y_pilot[va_idx]

        tree = DASTree(
            x=X_tr,
            y=y_tr,
            D=D_tr,
            gamma=Gamma_tr,
            candidate_thresholds=dast_candidate_thresholds(X_tr),
            min_leaf_size=min_leaf_size,
            value_type_dast=value_type_dast,
            action_method=action_method,
            treatment_cost=treatment_cost,
            logistic_action_c=logistic_action_c,
            standardize_logistic=standardize_logistic,
            standardize_variance=standardize_variance,
        )
        for M in tree.iter_leaf_counts(M_candidates):
            leaves_by_M[M].append(len(tree.leaf_nodes))

            if action_method == "logistic" and tree.can_reuse_logistic_actions():
                action_M = tree.logistic_leaf_actions()
            else:
                labels_train = tree.assign(X_tr)
                action_M = estimate_segment_policy(
                    tree.action_x,
                    y_tr,
                    D_tr,
                    labels_train,
                    method=action_method,
                    Gamma=Gamma_tr,
                    treatment_cost=treatment_cost,
                    logistic_action_c=logistic_action_c,
                )
            score_fold = dams_score(
                seg_model=tree,
                X_val=X_va,
                D_val=D_va,
                y_val=y_va,
                Gamma_val=Gamma_val,
                action=action_M,
                value_type_dams=value_type_dams,
                treatment_cost=treatment_cost,
            )
            scores_by_M[M].append(float(score_fold))
        if fold_tie_stats is not None:
            fold_tie_stats.append(tree.tie_stats())

    for M in M_candidates:
        fold_scores = scores_by_M[M]
        fold_leaves = leaves_by_M[M]
        score_M = float(np.mean(fold_scores))
        print(
            f"  M={M}: mean DAMS={score_M:.6f} "
            f"(folds={[f'{s:.6f}' for s in fold_scores]}, "
            f"leaves={fold_leaves})"
        )
        if _is_better_dams_candidate(M, score_M, best_M, best_score):
            best_score = score_M
            best_M = M

    print(
        f"\n✓ DAST: selected M = {best_M} with "
        f"{n_folds}-fold mean DAMS-score = {best_score:.6f}\n"
    )
    return best_M, best_score, H_full


def fit_dast_pilot_tree_at_M(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M,
    H_full,
    min_leaf_size,
    value_type_dast,
    action_method,
    treatment_cost: float = 0.0,
    *,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    standardize_logistic: bool = False,
    standardize_variance: bool = False,
):
    tree = DASTree(
        x=X_pilot,
        y=y_pilot,
        D=D_pilot,
        gamma=Gamma_pilot,
        candidate_thresholds=H_full,
        min_leaf_size=min_leaf_size,
        value_type_dast=value_type_dast,
        action_method=action_method,
        treatment_cost=treatment_cost,
        logistic_action_c=logistic_action_c,
        standardize_logistic=standardize_logistic,
        standardize_variance=standardize_variance,
    )
    tree.build(M)
    seg_labels_pilot = tree.assign(X_pilot)
    if action_method == "logistic" and tree.can_reuse_logistic_actions():
        action_pilot = tree.logistic_leaf_actions()
    else:
        action_pilot = estimate_segment_policy(
            tree.action_x,
            y_pilot,
            D_pilot,
            seg_labels_pilot,
            method=action_method,
            Gamma=Gamma_pilot,
            treatment_cost=treatment_cost,
            logistic_action_c=logistic_action_c,
        )
    return tree, seg_labels_pilot, action_pilot


def run_dast_all_M_curves(
    X_pilot,
    D_pilot,
    y_pilot,
    X_impl,
    Gamma_pilot,
    M_candidates,
    min_leaf_size,
    value_type_dast,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    standardize_logistic: bool = False,
    standardize_variance: bool = False,
    dams_folds,
):
    """
    K-fold DAMS-select best_M, then fit one pilot tree per candidate M for OPE curves.

    Returns best_M, dict[M] -> (seg_labels_impl, action_per_segment).
    """
    best_M, best_score, H_full = select_dast_M_via_dams(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        M_candidates,
        min_leaf_size,
        value_type_dast,
        value_type_dams,
        action_method,
        n_folds=n_folds,
        treatment_cost=treatment_cost,
        standardize_logistic=standardize_logistic,
        standardize_variance=standardize_variance,
        dams_folds=dams_folds,
        logistic_action_c=logistic_action_c,
    )
    pilot_by_M = {}
    for M in M_candidates:
        tree, _, action_pilot = fit_dast_pilot_tree_at_M(
            X_pilot,
            D_pilot,
            y_pilot,
            Gamma_pilot,
            M,
            H_full,
            min_leaf_size,
            value_type_dast,
            action_method,
            treatment_cost=treatment_cost,
            standardize_logistic=standardize_logistic,
            standardize_variance=standardize_variance,
            logistic_action_c=logistic_action_c,
        )
        seg_labels_impl = tree.assign(X_impl)
        pilot_by_M[M] = (seg_labels_impl, action_pilot)
        print(
            f"  Built pilot tree for M={M}: "
            f"actual leaves = {len(tree._get_leaf_nodes())}"
        )
    return best_M, pilot_by_M


def run_dast_dams(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    min_leaf_size,
    value_type_dast,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *,
    logistic_action_c: float = DEFAULT_LOGISTIC_ACTION_C,
    standardize_logistic: bool = False,
    standardize_variance: bool = False,
    dams_folds,
):
    fold_tie_stats = []
    best_M, _, H_full = select_dast_M_via_dams(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        M_candidates,
        min_leaf_size,
        value_type_dast,
        value_type_dams,
        action_method,
        n_folds=n_folds,
        treatment_cost=treatment_cost,
        logistic_action_c=logistic_action_c,
        standardize_logistic=standardize_logistic,
        standardize_variance=standardize_variance,
        dams_folds=dams_folds,
        fold_tie_stats=fold_tie_stats,
    )
    tree_final, seg_labels_pilot, action_full_pilot = fit_dast_pilot_tree_at_M(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        best_M,
        H_full,
        min_leaf_size,
        value_type_dast,
        action_method,
        treatment_cost=treatment_cost,
        logistic_action_c=logistic_action_c,
        standardize_logistic=standardize_logistic,
        standardize_variance=standardize_variance,
    )
    tree_final.dams_fold_tie_stats = fold_tie_stats
    return tree_final, seg_labels_pilot, best_M, action_full_pilot




def run_clr_segmentation(
    X_pilot,
    D_pilot,
    y_pilot,
    M_candidates,
    random_state,
    *, full_fits=None, standardize_logistic=False, standardize=True, clr_options=None,
):
    # Keep the large RF classifier out of the disk cache. Fit only the winner.
    best_seg, best_labels, best_M = _clr_pilot_candidates(
        X_pilot, D_pilot, y_pilot, M_candidates, random_state, full_fits=full_fits,
        standardize=standardize, standardize_logistic=standardize_logistic, clr_options=clr_options,
    )
    if full_fits is not None and best_seg is not None:
        classifier_started = perf_counter()
        best_seg.fit_classifier(X_pilot)
        # Only the BIC winner already has a classifier when DAMS starts.
        best_seg.pilot_fit_seconds += perf_counter() - classifier_started
        best_labels = best_seg.assign(X_pilot)

    return best_seg, best_labels, best_M


@_share_pilot("clr")
def _clr_pilot_candidates(
    X_pilot,
    D_pilot,
    y_pilot,
    M_candidates,
    random_state,
    *, full_fits=None, standardize_logistic=False, standardize=True, clr_options=None,
):
    best_M = None
    best_score = np.inf
    best_seg = None
    best_labels = None

    started = perf_counter()
    prepared = prepare_clr_features(X_pilot, D_pilot, standardize=standardize,
                                    standardize_logistic=standardize_logistic)
    prep_seconds = perf_counter() - started
    for M in M_candidates:
        seg = CLRSeg(
            n_segments=M,
            random_state=random_state,
            **(clr_options or {}),
        )
        fit_started = perf_counter()
        seg.fit(X_pilot, D_pilot, y_pilot, fit_classifier=full_fits is None,
                seeded=full_fits is not None, prepared=prepared)
        if full_fits is not None:
            seg.pilot_fit_seconds = prep_seconds + (perf_counter() - fit_started)
            full_fits[M] = seg
        bic = clr_bic_score(seg, X_pilot, D_pilot, y_pilot, prepared)
        print(f"CLR M={M} BIC={bic:.3f}")

        if bic < best_score and bic > -np.inf:
            best_score = bic
            best_M = M
            best_seg = seg
            if full_fits is None:
                best_labels = seg.assign(X_pilot)

    return best_seg, best_labels, best_M


def run_clr_dams_segmentation(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    random_state,
    value_type_dams,
    action_method,
    n_folds: int,
    treatment_cost: float = 0.0,
    *, full_fits=None, standardize_logistic=False,
    dams_folds, standardize=True, clr_options=None,
):
    print("\n" + "=" * 60)
    print("CLR_DAMS - selecting optimal K via K-fold DAMS")
    print("=" * 60)

    X_pilot, D_pilot, y_pilot, Gamma_pilot, fold_splits = _prepare_dams_kfold(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        n_folds=n_folds,
        M_candidates=M_candidates,
        dams_folds=dams_folds,
    )

    best_M, best_score = _select_cluster_M(
        "clr", X_pilot, D_pilot, y_pilot, fold_splits, M_candidates, random_state,
        action_method, value_type_dams, treatment_cost, standardize=standardize, seeded=full_fits is not None,
        standardize_logistic=standardize_logistic, clr_options=clr_options,
    )

    print(
        f"\n✓ CLR_DAMS: selected M = {best_M} with "
        f"{n_folds}-fold mean DAMS-score = {best_score:.6f}\n"
    )

    final_seg = full_fits.get(best_M) if full_fits is not None else None
    if final_seg is None:
        final_seg = CLRSeg(n_segments=best_M, random_state=random_state, **(clr_options or {}))
        final_seg.fit(X_pilot, D_pilot, y_pilot, seeded=full_fits is not None,
                      standardize_logistic=standardize_logistic, standardize=standardize)
    elif not hasattr(final_seg._core.clf, "classes_"):
        final_seg.fit_classifier(X_pilot)
    seg_labels_pilot = final_seg.assign(X_pilot)

    return final_seg, seg_labels_pilot, best_M


def _mst_candidate_thresholds(X):
    thresholds = {}
    for j in range(X.shape[1]):
        col = X[:, j]
        grid = np.unique(col)
        if len(grid) > 201:
            grid = np.unique(np.quantile(col, np.linspace(0, 1, num=201)))
        thresholds[j] = grid
    return thresholds


def fit_mst_fixed(X, D, y, *, max_depth, min_leaf_size, standardize_logistic=False,
                  split_loss="logistic"):
    """Fit one MST with the chosen depth and leaf constraint."""
    tree = MSTree(X, y, D, _mst_candidate_thresholds(X), min_leaf_size,
                  max_depth=max_depth, epsilon=0.0, standardize_logistic=standardize_logistic,
                  split_loss=split_loss)
    tree.build()
    for segment_id, leaf in enumerate(tree.leaf_nodes):
        leaf.segment_id = segment_id
    return tree, tree.assign(X)


def run_mst_dams(
    X_pilot,
    D_pilot,
    y_pilot,
    Gamma_pilot,
    M_candidates,
    min_leaf_size,
    value_type_dams,
    action_method,
    n_folds: int = 5,
    treatment_cost: float = 0.0,
    standardize_logistic: bool = False,
    *, dams_folds, legacy_variance_ties=False, split_loss="logistic",
):
    X_pilot, D_pilot, y_pilot, Gamma_pilot, fold_splits = _prepare_dams_kfold(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        n_folds=n_folds,
        M_candidates=M_candidates,
        dams_folds=dams_folds,
    )

    H_full = _mst_candidate_thresholds(X_pilot)

    depths = {M: int(np.ceil(np.log2(M))) for M in M_candidates}
    max_depth = max(depths.values())
    scores = {M: [] for M in depths}
    best_M = None
    best_score = -np.inf
    cv_label = _dams_cv_label(n_folds)

    print(f"\nTesting M candidates for MST with {cv_label} DAMS: {list(M_candidates)}")
    for tr_idx, va_idx, Gamma_tr, Gamma_val in fold_splits:
        X_tr, X_val = X_pilot[tr_idx], X_pilot[va_idx]
        D_tr, D_val = D_pilot[tr_idx], D_pilot[va_idx]
        y_tr, y_val = y_pilot[tr_idx], y_pilot[va_idx]
        H_fold = _mst_candidate_thresholds(X_tr)
        full_tree = MSTree(
            X_tr, y_tr, D_tr, H_fold, min_leaf_size, max_depth=max_depth,
            standardize_logistic=standardize_logistic, split_loss=split_loss,
        )
        full_tree.build()
        for M, depth in depths.items():
            # Depth truncation retains the original candidate definition for M.
            tree = full_tree.at_depth(depth)
            tree.prune_to_M(M, legacy_variance_ties=legacy_variance_ties)
            action_M = estimate_segment_policy(
                tree.logistic_x, y_tr, D_tr, tree.assign(X_tr), method=action_method,
                Gamma=Gamma_tr, treatment_cost=treatment_cost,
            )
            scores[M].append(float(dams_score(
                seg_model=tree, X_val=X_val, D_val=D_val, y_val=y_val,
                Gamma_val=Gamma_val, action=action_M, value_type_dams=value_type_dams,
                treatment_cost=treatment_cost,
            )))

    for M, fold_scores in scores.items():
        score_M = float(np.mean(fold_scores))
        print(
            f"  M={M}: mean DAMS={score_M:.6f} "
            f"(folds={[f'{s:.6f}' for s in fold_scores]})"
        )
        if _is_better_dams_candidate(M, score_M, best_M, best_score):
            best_score = score_M
            best_M = M

    print(
        f"\n✓ MST: selected M = {best_M} with "
        f"{cv_label} mean DAMS-score = {best_score:.6f}\n"
    )

    # Refit on full pilot
    print("Reusing candidate thresholds H_full on full pilot...")

    tree_final = MSTree(
        x=X_pilot,
        y=y_pilot,
        D=D_pilot,
        candidate_thresholds=H_full,
        min_leaf_size=min_leaf_size,
        max_depth=depths[best_M],
        epsilon=0.0,
        standardize_logistic=standardize_logistic, split_loss=split_loss,
    )
    tree_final.build()
    tree_final.prune_to_M(best_M, legacy_variance_ties=legacy_variance_ties)
    seg_labels_pilot = tree_final.assign(X_pilot)

    return tree_final, seg_labels_pilot, best_M
