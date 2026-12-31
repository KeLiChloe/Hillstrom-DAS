from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklift.datasets import fetch_hillstrom, fetch_criteo
from outcome_model import fit_mu_models, predict_mu_values
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from cohort_split import LAZADA_TEST_SHA256, cohort_indices, split_metadata

def split_pilot_impl(X, D, y, pilot_frac, random_state=0, return_indices=False):
    """
    Full data → pilot + implementation.

    If return_indices=True, also return cohort row indices (customer_id) for
    pilot and implementation splits. Indices refer to rows in the input cohort
    (0 .. len(X)-1) before the split.
    """
    if return_indices:
        indices = np.arange(len(X))
        idx_pilot, idx_impl, X_pilot, X_impl, D_pilot, D_impl, y_pilot, y_impl = (
            train_test_split(
                indices,
                X,
                D,
                y,
                train_size=pilot_frac,
                random_state=random_state,
            )
        )
        idx_pilot = np.asarray(idx_pilot, dtype=int)
        idx_impl = np.asarray(idx_impl, dtype=int)
    else:
        X_pilot, X_impl, D_pilot, D_impl, y_pilot, y_impl = train_test_split(
            X,
            D,
            y,
            train_size=pilot_frac,
            random_state=random_state,
        )

    # Convert to numpy arrays if they are pandas objects
    # This ensures consistent integer-based indexing (not label-based)
    if hasattr(X_pilot, "reset_index"):
        X_pilot = X_pilot.reset_index(drop=True).values
        X_impl = X_impl.reset_index(drop=True).values
    elif hasattr(X_pilot, "values"):
        X_pilot = X_pilot.values
        X_impl = X_impl.values

    if hasattr(D_pilot, "reset_index"):
        D_pilot = D_pilot.reset_index(drop=True).values
        D_impl = D_impl.reset_index(drop=True).values
    elif hasattr(D_pilot, "values"):
        D_pilot = D_pilot.values
        D_impl = D_impl.values

    if hasattr(y_pilot, "reset_index"):
        y_pilot = y_pilot.reset_index(drop=True).values
        y_impl = y_impl.reset_index(drop=True).values
    elif hasattr(y_pilot, "values"):
        y_pilot = y_pilot.values
        y_impl = y_impl.values

    if return_indices:
        return (
            X_pilot,
            X_impl,
            D_pilot,
            D_impl,
            y_pilot,
            y_impl,
            idx_pilot,
            idx_impl,
        )
    return X_pilot, X_impl, D_pilot, D_impl, y_pilot, y_impl


def verify_impl_customer_alignment(
    impl_customer_id,
    D_impl,
    y_impl,
    D_cohort,
    y_cohort,
    *,
    context="",
):
    """
    Ensure implementation rows match cohort rows indexed by customer_id.

    Row k must satisfy D_impl[k] == D_cohort[customer_id[k]] (same for y).
    customer_id values must be unique and lie in [0, len(D_cohort)).
    """
    prefix = f"{context}: " if context else ""
    cid = np.asarray(impl_customer_id, dtype=int)
    D_i = np.asarray(D_impl, dtype=int)
    y_i = np.asarray(y_impl, dtype=float)
    D_all = np.asarray(D_cohort, dtype=int)
    y_all = np.asarray(y_cohort, dtype=float)

    n = len(cid)
    if not (len(D_i) == len(y_i) == n):
        raise ValueError(
            f"{prefix}length mismatch: customer_id={n}, D_impl={len(D_i)}, "
            f"y_impl={len(y_i)}"
        )
    if n == 0:
        return
    if len(np.unique(cid)) != n:
        raise ValueError(f"{prefix}duplicate customer_id in implementation split")
    if cid.min() < 0 or cid.max() >= len(D_all):
        raise ValueError(
            f"{prefix}customer_id out of range [0, {len(D_all)}): "
            f"min={cid.min()}, max={cid.max()}"
        )
    if not np.array_equal(D_i, D_all[cid]):
        bad = np.where(D_i != D_all[cid])[0][:5]
        raise ValueError(
            f"{prefix}D_impl does not match D_cohort[customer_id] at rows {bad.tolist()}"
        )
    if not np.allclose(y_i, y_all[cid], rtol=0.0, atol=0.0, equal_nan=True):
        bad = np.where(~np.isclose(y_i, y_all[cid], equal_nan=True))[0][:5]
        raise ValueError(
            f"{prefix}y_impl does not match y_cohort[customer_id] at rows {bad.tolist()}"
        )


def split_seg_train_test(X_pilot, D_pilot, y_pilot, Gamma_pilot, test_frac):
    """
    Pilot → train_seg + val_seg

    不同 segmentation algorithm 会使用不同 test_frac。
    例如：
        KMeans → test_frac = 0
        DAST  → test_frac = 0.3
    """
    if test_frac <= 0:
        # No test split
        return (X_pilot, D_pilot, y_pilot, Gamma_pilot), (None, None, None, None)

    X_tr, X_val, D_tr, D_val, y_tr, y_val, Gamma_tr, Gamma_val = train_test_split(
        X_pilot,
        D_pilot,
        y_pilot,
        Gamma_pilot,
        test_size=test_frac,
        random_state=0,
    )

    if hasattr(X_tr, "reset_index"):
        X_tr = X_tr.reset_index(drop=True).values
        X_val = X_val.reset_index(drop=True).values
    elif hasattr(X_tr, "values"):
        X_tr = X_tr.values
        X_val = X_val.values

    if hasattr(D_tr, "reset_index"):
        D_tr = D_tr.reset_index(drop=True).values
        D_val = D_val.reset_index(drop=True).values
    elif hasattr(D_tr, "values"):
        D_tr = D_tr.values
        D_val = D_val.values

    if hasattr(y_tr, "reset_index"):
        y_tr = y_tr.reset_index(drop=True).values
        y_val = y_val.reset_index(drop=True).values
    elif hasattr(y_tr, "values"):
        y_tr = y_tr.values
        y_val = y_val.values

    return (X_tr, D_tr, y_tr, Gamma_tr), (X_val, D_val, y_val, Gamma_val)



HILLSTROM_CONTROL = "No E-Mail"
# Canonical integer codes for Hillstrom. DO NOT reorder — older pickles may use a
# different labeling (alphabetical Mens=0); backfill must remap via action_encoding.
HILLSTROM_ACTION_ORDER = (
    HILLSTROM_CONTROL,   # 0 = holdout (no cost / regression reference)
    "Mens E-Mail",       # 1
    "Womens E-Mail",     # 2
)


def load_hillstrom(sample_frac, seed, target_col, *, tuning=False, full_cohort=False, standardize=True):
    np.random.seed(seed)
    print("Loading Hillstrom dataset ...")
    print("(Using random seed =", seed, ")")

    X, y, D = fetch_hillstrom(
        target_col=target_col,
        return_X_y_t=True,
    )

    # 子采样
    split = split_metadata("hillstrom", full_cohort=full_cohort)
    if full_cohort:
        print(f"Full cohort: {split['experiment_rows']:,} rows, including {split['tuning_rows']:,} tuning rows")
    else:
        print(f"Fixed split: tuning={split['tuning_rows']:,}, experiment={split['experiment_rows']:,}")
    indices = cohort_indices(
        "hillstrom", len(X), sample_frac, seed, tuning=tuning, full_cohort=full_cohort,
    )
    X, y, D = X.iloc[indices].copy(), y.iloc[indices].copy(), D.iloc[indices].copy()

    if X.isna().any().any() or y.isna().any() or D.isna().any():
        raise ValueError("Missing data in fixed partition. Check the original scikit-uplift file.")
    X, y, D = X.reset_index(drop=True), y.reset_index(drop=True), D.reset_index(drop=True)
    print(f"Final sample size: {len(X)}")

    # Remove history_segment (to avoid parsing strings)
    if "history_segment" in X.columns:
        X = X.drop(columns=["history_segment"])

    # ====== one-hot encoding for remaining categorical ======
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    X_np = X.to_numpy(dtype=float)
    if standardize:
        X_np = StandardScaler().fit_transform(X_np)

    # reset index
    y = y.reset_index(drop=True)
    D = D.reset_index(drop=True)

    # ====== treatment mapping: control (No E-Mail) = 0, treatments = 1, 2 ======
    unique_segments = sorted(D.unique())
    seg2id = {seg: i for i, seg in enumerate(HILLSTROM_ACTION_ORDER)}
    unknown = set(unique_segments) - set(seg2id)
    if unknown:
        raise ValueError(
            f"Unexpected Hillstrom treatment labels: {sorted(unknown)}. "
            f"Expected {list(HILLSTROM_ACTION_ORDER)}."
        )
    D_np = D.map(seg2id).astype(int).values

    # ====== debugging info ======
    print("\n" + "=" * 60)
    print("DATA EXPLORATION (Hillstrom)")
    print("=" * 60)
    print("\n Basic Information:")
    print(f"   X shape: {X_np.shape} (n={X_np.shape[0]}, d={X_np.shape[1]})")
    print(f"   Unique treatments: {unique_segments}")
    print(f"   Mapped as: {seg2id}  (0={HILLSTROM_CONTROL!r} is control)")
    print(f"   Outcome mean (y): {y.mean():.6f}")

    # convert to numpy
    y_np = y.values.astype(float)

    return X_np, y_np, D_np

@lru_cache(maxsize=1)
def _read_local_criteo(csv_path, file_size, modified_ns):
    """Read the existing 10% CSV verbatim; cache until the file signature changes."""
    binary_dtypes = {name: "Int8" for name in ("treatment", "conversion", "visit", "exposure")}
    # Local mode must have exactly the sklift release's row order.
    digest = sha256()
    with open(csv_path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "020cfae1dab2ab02fa3d0cea89eccbc6f1e8ad32de43afbe142fbce4aa8f8b44":
        raise ValueError("Use the original scikit-uplift criteo10.csv.gz for the fixed split.")
    data = pd.read_csv(csv_path, dtype=binary_dtypes)
    required = [f"f{i}" for i in range(12)] + list(binary_dtypes)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Criteo CSV missing columns: {sorted(missing)}")
    print(f"Local Criteo: reading existing 10% file ({len(data)} rows), no extra subsampling")
    return data


def read_criteo_data(target_col, *, source="sklift", csv_path=None):
    """Load the original 10% data through sklift or directly from a local CSV."""
    if source == "sklift":
        return fetch_criteo(
            target_col=target_col, treatment_col="treatment",
            percent10=True, return_X_y_t=True,
        )
    if source != "local":
        raise ValueError(f"Unknown Criteo source: {source!r}; use 'sklift' or 'local'")
    if target_col not in ("conversion", "visit"):
        raise ValueError("Criteo target_col must be 'conversion' or 'visit'")
    path = Path(csv_path) if csv_path is not None else Path(__file__).resolve().parent / "data" / "criteo10.csv.gz"
    path = path.expanduser().resolve()
    info = path.stat()
    data = _read_local_criteo(str(path), info.st_size, info.st_mtime_ns)
    X = data[[f"f{i}" for i in range(12)]]
    return X, data[target_col], data["treatment"]


def load_criteo(sample_frac, seed, target_col, *, criteo_source="sklift",
                criteo_csv_path=None, tuning=False):
    np.random.seed(seed)
    print("Loading Criteo uplift dataset ...")
    print("(Using random seed =", seed, ")")
    
    X, y, D = read_criteo_data(
        target_col=target_col,
        source=criteo_source,
        csv_path=criteo_csv_path,
    )
    

    split = split_metadata("criteo")
    print(f"Fixed split: tuning={split['tuning_rows']:,}, experiment={split['experiment_rows']:,}")
    indices = cohort_indices("criteo", len(X), sample_frac, seed, tuning=tuning)
    X, y, D = X.iloc[indices].copy(), y.iloc[indices].copy(), D.iloc[indices].copy()
    
    if X.isna().any().any() or y.isna().any() or D.isna().any():
        raise ValueError("Missing data in fixed partition. Check the original scikit-uplift file.")
    X, y, D = X.reset_index(drop=True), y.reset_index(drop=True), D.reset_index(drop=True)
    print(f"Final sample size: {len(X)}")
    print(f"Positive ratio of y: {y.mean():.6f}")

    print("\n" + "=" * 60)
    print("DATA EXPLORATION")
    print("=" * 60)

    print("\n Basic Information:")
    print(f"   X shape: {X.shape} (n={X.shape[0]}, d={X.shape[1]})")

    # print("\n Outcome by Treatment:")
    # y_control = y[D == 0]
    # y_treated = y[D == 1]
    # print(f"   Control (D=0) - mean: {y_control.mean():.6f}, std: {y_control.std():.6f}")
    # print(f"   Treated (D=1) - mean: {y_treated.mean():.6f}, std: {y_treated.std():.6f}")
    # print(f"   Naive ATE: {y_treated.mean() - y_control.mean():.6f}")
    
    # # print ratio of treatment assignment (D=1) and positive outcomes
    # print("\n Treatment Assignment:")
    # print(f"   Treatment (D=1) ratio: {D.mean():.6f}")
    # print(f"   Positive Outcome (y=1) ratio: {y.mean():.6f}")

    # 转成 numpy
    X_np = X.values
    y_np = y.values
    D_np = D.values

    # scale X features
    # scaler = StandardScaler()
    # X_np = scaler.fit_transform(X_np)
    
    return X_np, y_np, D_np


LAZADA_TEST_PATH = Path(__file__).resolve().parent / "data" / "lazada" / "full_testset.csv"
LAZADA_FEATURES = tuple(f"f{i}" for i in range(83))


@lru_cache(maxsize=1)
def _read_lazada_test(path, file_size, modified_ns):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != LAZADA_TEST_SHA256:
            raise ValueError(f"{path}: expected the original Lazada randomized full_testset.csv in its published row order")
        source.seek(0)
        frame = pd.read_csv(source, usecols=[*LAZADA_FEATURES, "label", "is_treat"])
    X = frame.loc[:, list(LAZADA_FEATURES)].to_numpy(dtype=float)
    y = frame["label"].to_numpy()
    D = frame["is_treat"].to_numpy()
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all() or not np.isin(D, [0, 1]).all():
        raise ValueError(f"{path}: invalid Lazada features, outcomes, or actions")
    return X, y.astype(float), D.astype(int)


def load_lazada(sample_frac, seed, target_col, *, tuning=False):
    """Load a sample from the fixed Lazada randomized tuning or experiment pool."""
    if target_col != "response":
        raise ValueError("Lazada supports target=response (the published binary label)")
    path = LAZADA_TEST_PATH
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing {path}. Extract full_testset.csv from the authors' Lazada data release."
        ) from exc
    X, y, D = _read_lazada_test(path, info.st_size, info.st_mtime_ns)
    split = split_metadata("lazada")
    indices = cohort_indices("lazada", len(X), sample_frac, seed, tuning=tuning)
    print(f"Lazada randomized test: tuning={split['tuning_rows']:,}, "
          f"experiment={split['experiment_rows']:,}, selected={len(indices):,} "
          f"({'tuning' if tuning else 'experiment'})")
    return X[indices], y[indices], D[indices]


def mu_loader_options(dataset):
    # Outcome models fit their own preprocessing on training rows.
    return {"standardize": False} if dataset == "hillstrom" else {}


def segmentation_scaler(dataset, X):
    """Reproduce the original Hillstrom transform when resuming older checkpoints."""
    return StandardScaler().fit(X) if dataset == "hillstrom" else None


DATASET_LOADERS = {"hillstrom": load_hillstrom, "criteo": load_criteo, "lazada": load_lazada}


# =========================================================
# 1. pilot / implementation 划分 + outcome model + Gamma (K-action)
# =========================================================
def _crossfit_pilot_mu(X, D, y, actions, mu_model_type, mu_hparams, n_folds, *, target=None):
    if not 2 <= n_folds <= len(X):
        raise ValueError(f"mu_crossfit_folds must be between 2 and pilot size ({len(X)}).")

    strata = D
    if np.isin(y, [0, 1]).all():
        # Balance rare conversions within each treatment arm when possible.
        strata = 2 * D + y.astype(int)

    if np.unique(strata, return_counts=True)[1].max() >= n_folds:
        splits = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0).split(X, strata)
    else:
        splits = KFold(n_splits=n_folds, shuffle=True, random_state=0).split(X)
    predictions = np.empty((len(X), len(actions)), dtype=float)
    for fold, (train, held_out) in enumerate(splits, start=1):
        if not np.array_equal(np.unique(D[train]), actions):
            raise ValueError(f"μ cross-fitting fold {fold} has a missing training treatment arm.")
        try:
            models = fit_mu_models(X[train], D[train], y[train], mu_model_type, mu_hparams=mu_hparams, target=target)
        except ValueError as exc:
            raise ValueError(f"μ cross-fitting fold {fold} could not fit its outcome models: {exc}") from exc
        for action in actions:
            predictions[held_out, action] = predict_mu_values(models[action], X[held_out])
    return predictions


def prepare_pilot_impl(
    X, y, D, pilot_frac, mu_model_type, return_impl_customer_id=False, mu_hparams=None,
    *, target=None, mu_crossfit_folds: int | None = None, timings: dict | None = None,
):
    """Prepare pilot and implementation data, appending OOF μ when enabled."""
    print("\n" + "=" * 60)
    print("Split & fit outcome models")
    print("=" * 60)

    # Always split with cohort indices so pilot/impl membership does not depend
    # on whether offline storage is enabled later in run_sims.py.
    (
        X_pilot,
        X_impl,
        D_pilot,
        D_impl,
        y_pilot,
        y_impl,
        _idx_pilot,
        impl_customer_id,
    ) = split_pilot_impl(
        X, D, y, pilot_frac=pilot_frac, return_indices=True
    )
    impl_customer_id = np.asarray(impl_customer_id, dtype=int)
    print(f"Pilot size: {len(X_pilot)}, Implementation size: {len(X_impl)}")

    X_pilot = np.asarray(X_pilot)
    X_impl = np.asarray(X_impl)
    D_pilot = np.asarray(D_pilot).astype(int)
    D_impl = np.asarray(D_impl).astype(int)
    y_pilot = np.asarray(y_pilot, dtype=float)
    y_impl = np.asarray(y_impl, dtype=float)

    verify_impl_customer_alignment(
        impl_customer_id,
        D_impl,
        y_impl,
        D,
        y,
        context="prepare_pilot_impl",
    )

    # ---- 2) fit μ_a models----
    fit_started = perf_counter()
    mu_pilot_models = fit_mu_models(
        X_pilot,
        D_pilot,
        y_pilot,
        mu_model_type=mu_model_type,
        mu_hparams=mu_hparams, target=target,
    )

    mu_fit_finished = perf_counter()
    K = int(np.max(D)) + 1   # 用全数据 D，不用 D_pilot
    actions = np.arange(K, dtype=int)
    
    # ---- 检查所有 action 是否都有模型 ----
    missing_actions = set(actions.tolist()) - set(mu_pilot_models.keys())
    if missing_actions:
        raise ValueError(
            f"Pilot split resulted in missing actions: {sorted(missing_actions)}. "
            f"These actions have no samples in pilot data. "
            f"Consider increasing pilot_frac or sample_frac."
        )

    N_pilot = X_pilot.shape[0]
    mu_pilot_oof = None
    crossfit_started = perf_counter()
    if mu_crossfit_folds is not None:
        print(f"Cross-fitting pilot μ with {mu_crossfit_folds} folds")
        mu_pilot_oof = _crossfit_pilot_mu(
            X_pilot, D_pilot, y_pilot, actions, mu_model_type, mu_hparams, mu_crossfit_folds, target=target,
        )

    gamma_started = perf_counter()
    # ---- 3) build Gamma_pilot: (N, K) ----
    Gamma_pilot = np.zeros((N_pilot, K), dtype=float)

    for a in actions:
        mask_a = (D_pilot == a)
        e_a = max(mask_a.mean(), 1e-6)

        model_a = mu_pilot_models[a]
        is_clf = hasattr(model_a, "predict_proba")

        mu_a_hat = (
            predict_mu_values(model_a, X_pilot) if mu_pilot_oof is None else mu_pilot_oof[:, a]
        )

        # （可选）一致性检查：clf 时 y 必须二元
        if is_clf:
            uy = np.unique(y_pilot)
            if not set(uy.tolist()).issubset({0, 1}):
                raise ValueError("Classifier mu requires y_pilot in {0,1}.")

        Gamma_pilot[:, a] = mu_a_hat + (mask_a.astype(float) / e_a) * (y_pilot - mu_a_hat)

        
    if timings is not None:
        finished = perf_counter()
        timings.update(
            common_time=finished - fit_started,
            pilot_mu_fit_time=mu_fit_finished - fit_started,
            pilot_mu_crossfit_time=(
                gamma_started - crossfit_started if mu_pilot_oof is not None else 0.0
            ),
            pilot_dr_score_time=finished - gamma_started,
        )

    out = (
        X_pilot,
        X_impl,
        D_pilot,
        D_impl,
        y_pilot,
        y_impl,
        mu_pilot_models,
        Gamma_pilot,
    )
    if return_impl_customer_id:
        out += (impl_customer_id,)
    if mu_pilot_oof is not None:
        out += (mu_pilot_oof,)
    return out
