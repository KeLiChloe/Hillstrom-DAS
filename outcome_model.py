# outcome_model.py

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from lightgbm import LGBMRegressor, LGBMClassifier

LIGHTGBM_CLASSIFIER_POS_WEIGHT = 1.0
SCALED_MU_TYPES = frozenset({"mlp_reg", "mlp_clf", "logistic"})
CLASSIFIER_MU_TYPES = frozenset({"logistic", "mlp_clf", "lightgbm_clf", "xgboost_clf"})


def mu_preprocessing(model_type, target):
    return {
        "standardize": model_type in SCALED_MU_TYPES,
        "clip_binary_mu": target in {"conversion", "visit", "response"} and not is_classifier_mu_type(model_type),
    }


def is_classifier_mu_type(mu_model_type: str) -> bool:
    return mu_model_type in CLASSIFIER_MU_TYPES


def tau_model_type_from_mu(mu_model_type: str) -> str:
    """
    Map classifier mu types to regression analogues for continuous tau/CATE heads
    (DR-learner second stage, X-learner effect models).
    """
    return {
        "logistic": "linear",
        "mlp_clf": "mlp_reg",
        "lightgbm_clf": "lightgbm_reg",
        "xgboost_clf": "xgboost_reg",
    }.get(mu_model_type, mu_model_type)


def _coerce_hparams(params: dict | None) -> dict:
    """JSON may store tuples as lists (e.g. hidden_layer_sizes)."""
    if not params:
        return {}
    out = dict(params)
    hls = out.get("hidden_layer_sizes")
    if isinstance(hls, list):
        out["hidden_layer_sizes"] = tuple(hls)
    return out


def make_mu_model(mu_model_type: str, *, random_state: int = 42, y=None, params: dict | None = None, target=None):
    """Build an outcome head, or an unbounded effect head when y is omitted."""
    model = _make_estimator(mu_model_type, random_state=random_state, y=y, params=params)
    if mu_model_type in SCALED_MU_TYPES:
        model = make_pipeline(StandardScaler(), model)
    if y is not None and not is_classifier_mu_type(mu_model_type):
        # A continuous target can happen to contain only zeros and ones in a small fold.
        model.clip_binary_mu = (
            mu_preprocessing(mu_model_type, target)["clip_binary_mu"]
            if target is not None else bool(np.isin(y, [0, 1]).all())
        )
    return model


def _make_estimator(mu_model_type, *, random_state, y, params):
    """
    Shared sklearn estimator factory for all mu heads (OPE + meta-learners).

    Pass y when building lightgbm_clf to check that both classes are present.
    Optional ``params`` overrides constructor defaults (from finetune JSON).
    ``random_state`` always comes from the caller (per-sim seed), not from params.
    """
    p = _coerce_hparams(params)

    if mu_model_type in ("lightgbm_reg", "lightgbm_clf"):
        # Experiments already parallelize across jobs. Keep each LightGBM
        # fit and prediction single-threaded even with saved tuning overrides.
        for alias in ("num_threads", "num_thread", "nthread", "nthreads"):
            p.pop(alias, None)
        p["n_jobs"] = 1

    if mu_model_type == "linear":
        # LinearRegression has no useful tunable params in our grid.
        return LinearRegression()

    if mu_model_type == "mlp_reg":
        kwargs = dict(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=5000,
            early_stopping=True,
            random_state=random_state,
        )
        kwargs.update(p)
        kwargs["random_state"] = random_state
        return MLPRegressor(**kwargs)

    if mu_model_type == "lightgbm_reg":
        kwargs = dict(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            verbosity=-1,
            random_state=random_state,
        )
        kwargs.update(p)
        kwargs["random_state"] = random_state
        kwargs.setdefault("verbosity", -1)
        return LGBMRegressor(**kwargs)

    if mu_model_type in ("xgboost_reg", "xgboost_clf"):
        # Optional dependency: other heads remain usable without XGBoost.
        from xgboost import XGBClassifier, XGBRegressor

        classifier = mu_model_type == "xgboost_clf"
        kwargs = dict(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_child_weight=1,
            tree_method="hist",
            n_jobs=1,
            verbosity=0,
        )
        kwargs.update(p)
        kwargs["random_state"] = random_state
        kwargs["objective"] = "binary:logistic" if classifier else "reg:squarederror"
        estimator = XGBClassifier if classifier else XGBRegressor
        return estimator(**kwargs)

    if mu_model_type == "logistic":
        kwargs = dict(max_iter=500, random_state=random_state)
        kwargs.update(p)
        kwargs["random_state"] = random_state
        return LogisticRegression(**kwargs)

    if mu_model_type == "mlp_clf":
        kwargs = dict(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=5000,
            early_stopping=True,
            random_state=random_state,
        )
        kwargs.update(p)
        kwargs["random_state"] = random_state
        return MLPClassifier(**kwargs)

    if mu_model_type == "lightgbm_clf":
        if y is None:
            raise ValueError("lightgbm_clf requires y to verify both outcome classes.")
        y = np.asarray(y)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"y is degenerate (n_pos={n_pos}, n_neg={n_neg})")
        kwargs = dict(
            objective="binary",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            verbosity=-1,
            random_state=random_state,
        )
        kwargs.update(p)
        kwargs["random_state"] = random_state
        kwargs.setdefault("verbosity", -1)
        # This head estimates a response probability using unweighted log loss.
        for alias in ("unbalance", "unbalanced_sets"):
            kwargs.pop(alias, None)
        kwargs.update(objective="binary", class_weight=None, is_unbalance=False,
                      scale_pos_weight=LIGHTGBM_CLASSIFIER_POS_WEIGHT)
        return LGBMClassifier(**kwargs)

    raise ValueError(f"Unknown mu_model_type: {mu_model_type}")


def predict_mu_values(model, X) -> np.ndarray:
    """Return mu(x)=E[Y|X]: regressor predict or classifier P(y=1|X)."""
    X = np.asarray(X)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(float)
    prediction = model.predict(X).astype(float)
    if getattr(model, "clip_binary_mu", False):
        return np.clip(prediction, 0.0, 1.0)
    return prediction


def _safe_fit(model, X, y, min_pos=1):
    """
    - y 只有一个取值 => 报错
    - 若是 {0,1} 二分类 => 正类数 < min_pos 报错（默认 1：至少要有一个正例）
    """
    y = np.asarray(y)
    uniq = np.unique(y)
    if uniq.size <= 1:
        raise ValueError(f"y has only one unique value: {uniq[0]}")

    if set(uniq.tolist()).issubset({0, 1}):
        n_pos = int((y == 1).sum())
        if n_pos < int(min_pos):
            raise ValueError(f"too few positives: n_pos={n_pos} < {min_pos}")

    model.fit(X, y)
    return model


def fit_mu_models(X, D, y, mu_model_type, random_state=42, mu_hparams=None, *, target=None):
    """
    对每个 action a 拟合 μ_a(x) = E[Y|X,D=a].
    Classifiers return P(y=1|x); regressors return E[Y|x].
    """
    X = np.asarray(X)
    D = np.asarray(D)
    y = np.asarray(y)

    actions = np.unique(D)
    mu_models = {}

    for a in actions:
        mask_a = (D == a)
        Xa, ya = X[mask_a], y[mask_a]
        if Xa.shape[0] == 0:
            raise ValueError(f"No samples for action {a}")

        model = make_mu_model(
            mu_model_type,
            random_state=random_state,
            y=ya, target=target,
            params=mu_hparams,
        )
        model = _safe_fit(model, Xa, ya, min_pos=1)
        mu_models[int(a)] = model

    return mu_models
