"""Canonical on-disk hyperparameters (tuned once per dataset/target)."""

from __future__ import annotations

import json
import fcntl
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from cohort_split import validate_tuning_partition

# Always relative to repo root (this file's directory), not process cwd.
_REPO_ROOT = Path(__file__).resolve().parent
HPARAMS_ROOT = _REPO_ROOT / "hparams_jan"

# All μ factory types we support; finetune writes one entry per type.
ALL_MU_MODEL_TYPES = (
    "linear",
    "mlp_reg",
    "lightgbm_reg",
    "logistic",
    "mlp_clf",
    "lightgbm_clf",
    "xgboost_reg",
    "xgboost_clf",
)

DEFAULT_LEAF_GRID = (5, 10, 20, 50)
DEFAULT_DAST_LEAF_GRID = (*DEFAULT_LEAF_GRID, 100)
MST_TUNING_METRIC = "log_loss"
DAST_PROTOCOL_KEYS = (
    "value_type_dast",
    "value_type_dams",
    "mu_model_type",
    "treatment_cost",
)


def normalize_treatment_cost(value: Any) -> float:
    if value is None:
        return 0.0
    cost = float(value)
    if cost < 0:
        raise ValueError(f"treatment_cost must be >= 0, got {cost}")
    return cost


def dast_config_key(
    *,
    mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    treatment_cost: float = 0.0,
) -> str:
    """Stable key so different leaf protocols coexist in one JSON."""
    base = "|".join(
        [
            str(mu_model_type),
            str(value_type_dast),
            str(value_type_dams),
        ]
    )
    cost = normalize_treatment_cost(treatment_cost)
    if cost == 0.0:
        return base
    return f"{base}|cost={cost:g}"


def _is_legacy_flat_dast(dast: dict) -> bool:
    """Old format: single block with top-level min_leaf_size (+ protocol)."""
    return isinstance(dast, dict) and "min_leaf_size" in dast


def normalize_dast_store(dast: dict | None) -> dict[str, dict]:
    """
    Return keyed store: {config_key: entry}.

    Migrates legacy flat dast (one global block) into a single keyed entry when
    the corresponding protocol fields are present.
    """
    if not isinstance(dast, dict) or not dast:
        return {}

    if not _is_legacy_flat_dast(dast):
        out: dict[str, dict] = {}
        for key, entry in dast.items():
            if not isinstance(entry, dict) or "min_leaf_size" not in entry:
                continue
            key = str(key)
            parts = key.split("|")
            # Legacy keys included the action method between μ and value types.
            if len(parts) >= 4 and parts[1] in {"diff_in_means", "gamma", "logistic"}:
                key = "|".join([parts[0], *parts[2:]])
            entry = dict(entry)
            if entry.get("metric") != "aipw_net_policy_value" and isinstance(entry.get("protocol"), dict):
                entry["protocol"] = {
                    field: value for field, value in entry["protocol"].items()
                    if field != "action_method"
                }
            if key in out and out[key] != entry:
                raise ValueError(f"Multiple distinct DAST leaf results map to {key!r}.")
            out[key] = entry
        return out

    protocol = dast.get("protocol") or {}
    try:
        key = dast_config_key(
            mu_model_type=str(protocol["mu_model_type"]),
            value_type_dast=str(protocol["value_type_dast"]),
            value_type_dams=str(protocol["value_type_dams"]),
        )
    except KeyError:
        # Incomplete legacy protocol — keep under a placeholder so data is not lost.
        key = "_legacy_unkeyed"
    return normalize_dast_store({key: dast})


def upsert_dast_entry(
    existing_dast: dict | None,
    entry: dict,
    *,
    mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    treatment_cost: float = 0.0,
) -> dict[str, dict]:
    """Insert/overwrite one config entry; preserve other configs."""
    store = normalize_dast_store(existing_dast)
    key = dast_config_key(
        mu_model_type=mu_model_type,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        treatment_cost=treatment_cost,
    )
    store[key] = entry
    return store


def get_dast_entry(
    dast: dict | None,
    *,
    mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    treatment_cost: float = 0.0,
    fallback_to_cost_zero: bool = True,
) -> dict | None:
    """
    Look up a leaf-tuning entry.

    When fallback_to_cost_zero is True, treatment_cost > 0 with no cost-specific
    entry reuses the cost=0 min_leaf_size (same grid for all cost sweeps).
    """
    store = normalize_dast_store(dast)
    key = dast_config_key(
        mu_model_type=mu_model_type,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        treatment_cost=treatment_cost,
    )
    entry = store.get(key)
    if isinstance(entry, dict):
        return entry

    if not fallback_to_cost_zero:
        return None

    cost = normalize_treatment_cost(treatment_cost)
    if cost != 0.0:
        fallback_key = dast_config_key(
            mu_model_type=mu_model_type,
            value_type_dast=value_type_dast,
            value_type_dams=value_type_dams,
            treatment_cost=0.0,
        )
        entry = store.get(fallback_key)
        if isinstance(entry, dict):
            return entry
    return None


def default_mu_hparams_path(dataset: str, target: str) -> Path:
    """Return the parameter file for the active tuning partition."""
    return HPARAMS_ROOT / dataset / f"{target}.json"


def _experiment_hparams_path(dataset: str, target: str, explicit_path=None) -> Path:
    path = Path(explicit_path) if explicit_path else default_mu_hparams_path(dataset, target)
    path = path.resolve()
    if not path.is_relative_to(HPARAMS_ROOT.resolve()):
        raise ValueError(f"Experiment hyperparameters must be under {HPARAMS_ROOT}: {path}")
    return path


def load_hparams_payload(path: str | Path | None) -> dict | None:
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def selection_key(mu_model_type, treatment_cost):
    return f"{mu_model_type}|cost={normalize_treatment_cost(treatment_cost):g}"


def mst_tuning_key(split_loss):
    return "arm_bernoulli_log_loss" if split_loss == "arm_bernoulli" else MST_TUNING_METRIC


def load_mst_config(path, *, split_loss="logistic"):
    payload = load_hparams_payload(path) or {}
    entries = payload.get("mst", {})
    entry = entries.get(mst_tuning_key(split_loss), entries.get(MST_TUNING_METRIC))
    if entry is None or entry.get("metric") != MST_TUNING_METRIC:
        raise KeyError(
            f"{path}: missing MST parameters selected by validation log loss. "
            "Run python scripts/finetune/finetune_mst.py for this dataset and target first."
        )
    config = {name: entry.get(name) for name in ("max_depth", "min_leaf_size")}
    for name, value in config.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{path}: invalid MST {name}")
    return config


def load_policytree_config(path):
    from policytree import DEFAULT_POLICYTREE_CONFIG

    payload = load_hparams_payload(path) or {}
    entries = payload.get("policytree", {})
    # Existing zero-cost runs used the same tuning objective.
    entry = entries.get("shared", entries.get("cost=0"))
    if entry is None:
        raise KeyError(
            f"{path}: missing shared Policy Tree parameters. "
            "Run python scripts/finetune/finetune_policytree.py for this dataset and target first."
        )
    config = {name: entry[name] for name in DEFAULT_POLICYTREE_CONFIG}
    for name in ("depth", "split_step", "min_node_size"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{path}: invalid Policy Tree {name}")
    search_depth = config["search_depth"]
    if search_depth is not None and (type(search_depth) is not int or not 1 <= search_depth < config["depth"]):
        raise ValueError(f"{path}: invalid Policy Tree search_depth")
    return config


def logistic_action_key(mu_model_type, value_type_dast, value_type_dams, treatment_cost,
                        min_leaf_size, n_folds, M_candidates):
    base = dast_config_key(mu_model_type=mu_model_type, value_type_dast=value_type_dast,
                           value_type_dams=value_type_dams, treatment_cost=treatment_cost)
    segments = ",".join(map(str, M_candidates))
    return f"{base}|leaf={min_leaf_size}|folds={n_folds}|M={segments}"


def tuned_mlp_params(payload, model):
    """Track downstream fits only for MLP checkpoints with the new training rule."""
    if model in ("mlp_reg", "mlp_clf"):
        params = _params_for_type(payload, model) or {}
        if params.get("early_stopping") is False:
            return params
    return None


def load_logistic_action_c(path, key):
    """Require the tuned C for this experiment configuration."""
    from math import isfinite

    payload = load_hparams_payload(path) or {}
    entry = payload.get("logistic_action", {}).get(key)
    if entry is None or entry.get("C") is None:
        raise KeyError(f"{path}: missing Logistic action C for {key}. "
                       "Run TUNE=logistic_action bash scripts/finetune/run_finetune_dast.sh.")
    params = tuned_mlp_params(payload, key.split("|", 1)[0])
    if params is not None and (entry.get("protocol") or {}).get("mlp_params") != params:
        raise IncompleteTuningError(f"{path}: Logistic action C for {key} predates the current MLP. "
                                    "Re-run TUNE=logistic_action bash scripts/finetune/run_finetune_dast.sh.")
    c = float(entry["C"])
    if not isfinite(c) or c <= 0:
        raise ValueError(f"{path}: invalid Logistic action C for {key}")
    return c


def selected_value_type(dataset, target, mu_model_type, treatment_cost, explicit_path=None):
    """Resolve the winning value type before looking up its matching leaf size."""
    path = explicit_path or default_mu_hparams_path(dataset, target)
    payload = load_hparams_payload(path)
    if not payload:
        return "hybrid"  # resolve_hparams reports missing model files.
    validate_tuning_partition(payload, dataset, target)
    return _value_type_for_payload(payload, path, mu_model_type, treatment_cost)


class IncompleteTuningError(ValueError):
    """The candidate parameter file has tuning results that are not ready yet."""


def _value_type_for_payload(payload, path, mu_model_type, treatment_cost, *, required=False):
    selections = payload.get("dast_selection", {})
    for cost in (treatment_cost, 0.0):
        winner = selections.get(selection_key(mu_model_type, cost))
        if winner is not None:
            if winner["status"] != "complete":
                raise IncompleteTuningError(f"DAST tuning is incomplete in {path}")
            return winner["value_type"]
    if required:
        raise KeyError(f"{path}: missing DAST value_type selection for {mu_model_type}. "
                       "Run TUNE=dast bash scripts/finetune/run_finetune_dast.sh.")
    return "hybrid"  # Experiments without DAST do not need a selected value type.


# Backwards-compatible alias
load_mu_hparams_payload = load_hparams_payload


def save_hparams_payload(path: str | Path, payload: dict) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".hparams-") as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        temporary.replace(path)
    return path


@contextmanager
def edit_hparams_payload(path: str | Path):
    """Serialize a read/modify/write update without locking during model fitting."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        payload = load_hparams_payload(path) or {}
        yield payload
        save_hparams_payload(path, payload)


def merge_hparams_payload(existing: dict | None, updates: dict) -> dict:
    """Shallow-merge top-level keys; nested dicts under known keys are replaced by update."""
    out: dict[str, Any] = dict(existing or {})
    for key, value in updates.items():
        out[key] = value
    return out


def _params_for_type(payload: dict, mu_model_type: str) -> dict | None:
    """
    Support current format (models[type].params) and legacy
    ({ope: {params}, meta: {params}}) for one-off migration.
    Empty params dict → None (factory defaults for that type, e.g. linear).
    """
    models = payload.get("models")
    if isinstance(models, dict) and mu_model_type in models:
        params = (models[mu_model_type] or {}).get("params")
        if isinstance(params, dict) and not params:
            return None
        return params if isinstance(params, dict) else None

    for key in ("ope", "meta"):
        block = payload.get(key) or {}
        if block.get("mu_model_type") == mu_model_type:
            params = block.get("params")
            if isinstance(params, dict) and not params:
                return None
            return params if isinstance(params, dict) else None
    return None


def _has_type(payload: dict, mu_model_type: str) -> bool:
    models = payload.get("models")
    if isinstance(models, dict) and mu_model_type in models:
        return True
    for key in ("ope", "meta"):
        if (payload.get(key) or {}).get("mu_model_type") == mu_model_type:
            return True
    return False


def _require_models(
    payload: dict,
    path: Path,
    mu_model_type: str,
    meta_learner_mu_model_type: str,
    *,
    dataset: str,
    target: str,
) -> tuple[dict | None, dict | None]:
    missing = [
        mtype
        for mtype in dict.fromkeys((mu_model_type, meta_learner_mu_model_type))
        if not _has_type(payload, mtype)
    ]
    if missing:
        available = sorted((payload.get("models") or {}).keys()) or [
            (payload.get("ope") or {}).get("mu_model_type"),
            (payload.get("meta") or {}).get("mu_model_type"),
        ]
        raise KeyError(
            f"μ hparams file {path.resolve()} missing type(s) {missing}; "
            f"available={available}. Re-run python scripts/finetune/finetune_mu.py for {dataset}/{target}."
        )
    return (
        _params_for_type(payload, mu_model_type),
        _params_for_type(payload, meta_learner_mu_model_type),
    )


def _require_dast_leaf(
    payload: dict,
    path: Path,
    *,
    dataset: str,
    target: str,
    value_type_dast: str,
    value_type_dams: str,
    mu_model_type: str,
    treatment_cost: float = 0.0,
) -> int:
    entry = get_dast_entry(
        payload.get("dast"),
        mu_model_type=mu_model_type,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        treatment_cost=treatment_cost,
    )
    lookup_key = dast_config_key(
        mu_model_type=mu_model_type,
        value_type_dast=value_type_dast,
        value_type_dams=value_type_dams,
        treatment_cost=treatment_cost,
    )
    resolved_key = lookup_key
    if entry is not None and normalize_treatment_cost(treatment_cost) != 0.0:
        store = normalize_dast_store(payload.get("dast"))
        if lookup_key not in store:
            resolved_key = dast_config_key(
                mu_model_type=mu_model_type,
                value_type_dast=value_type_dast,
                value_type_dams=value_type_dams,
                treatment_cost=0.0,
            )
    key = resolved_key
    if entry is None or "min_leaf_size" not in entry:
        available = sorted(normalize_dast_store(payload.get("dast")).keys())
        raise KeyError(
            f"hparams file {path.resolve()} missing dast entry for {key!r}.\n"
            f"  available={available}\n"
            f"  Run: python scripts/finetune/finetune_dast.py --dataset {dataset} --target {target} "
            f"--mu_model_type {mu_model_type}"
        )
    if entry.get("min_leaf_size") is None:
        raise KeyError(
            f"dast[{key!r}] in {path.resolve()} has no min_leaf_size yet "
            f"(leaf finetune interrupted before first grid point)."
        )
    if entry.get("status") == "in_progress":
        raise IncompleteTuningError(
            f"dast[{key!r}] in {path.resolve()} is still status=in_progress.\n"
            f"  Re-run python scripts/finetune/finetune_dast.py to completion before starting experiments."
        )

    # Validate the settings shared by the key and protocol.
    protocol = entry.get("protocol") or {}
    params = tuned_mlp_params(payload, mu_model_type)
    if params is not None and protocol.get("mlp_params") != params:
        raise IncompleteTuningError(f"{path}: DAST for {key} predates the current MLP. "
                                    "Re-run TUNE=dast bash scripts/finetune/run_finetune_dast.sh.")
    expected = {
        "value_type_dast": value_type_dast,
        "value_type_dams": value_type_dams,
        "mu_model_type": mu_model_type,
    }
    mismatches = []
    for k, want in expected.items():
        got = protocol.get(k)
        if got is None:
            mismatches.append(f"{k}: missing in dast[].protocol (expected {want!r})")
        elif str(got) != str(want):
            mismatches.append(f"{k}: protocol={got!r}, run={want!r}")
    if mismatches:
        raise ValueError(
            f"dast[{key!r}] protocol in {path.resolve()} does not match this run:\n  "
            + "\n  ".join(mismatches)
            + "\n  Re-run python scripts/finetune/finetune_dast.py with the same method settings, or change the run."
        )

    return int(entry["min_leaf_size"])


def resolve_mu_hparams(
    *,
    dataset: str,
    target: str,
    mu_model_type: str,
    meta_learner_mu_model_type: str,
    explicit_path: str | None = None,
) -> tuple[str, dict | None, dict | None]:
    """μ-only resolve (legacy). Prefer resolve_hparams for experiments."""
    path, ope, meta, _leaf = resolve_hparams(
        dataset=dataset,
        target=target,
        mu_model_type=mu_model_type,
        meta_learner_mu_model_type=meta_learner_mu_model_type,
        value_type_dast="hybrid",
        value_type_dams="hybrid",
        explicit_path=explicit_path,
        require_leaf=False,
    )
    return path, ope, meta


def resolve_hparams(
    *,
    dataset: str,
    target: str,
    mu_model_type: str,
    meta_learner_mu_model_type: str,
    value_type_dast: str,
    value_type_dams: str,
    explicit_path: str | None = None,
    require_leaf: bool = True,
    treatment_cost: float = 0.0,
) -> tuple[str, dict | None, dict | None, int | None]:
    """
    Load the experiment parameters from hparams_jan.

    Returns (path, ope_params, meta_params, min_leaf_size).
    Raises if file/models missing; if require_leaf, also requires dast + protocol match.
    """
    path = _experiment_hparams_path(dataset, target, explicit_path)
    payload = load_hparams_payload(path)
    if payload is None:
        raise FileNotFoundError(
            f"Required hparams file not found: {path.resolve()}\n"
            f"  Run: python scripts/finetune/finetune_mu.py --dataset {dataset} --target {target}"
        )

    validate_tuning_partition(payload, dataset, target)
    ope, meta = _require_models(
        payload,
        path,
        mu_model_type,
        meta_learner_mu_model_type,
        dataset=dataset,
        target=target,
    )

    leaf: int | None = None
    if require_leaf:
        leaf = _require_dast_leaf(
            payload,
            path,
            dataset=dataset,
            target=target,
            value_type_dast=value_type_dast,
            value_type_dams=value_type_dams,
            mu_model_type=mu_model_type,
            treatment_cost=treatment_cost,
        )

    return str(path.resolve()), ope, meta, leaf


def resolve_experiment_hparams(
    *, dataset, target, mu_model_type, value_type, require_leaf,
    treatment_cost=0.0, explicit_path=None,
):
    """Resolve the required experiment configuration within hparams_jan."""
    path = _experiment_hparams_path(dataset, target, explicit_path)
    payload = load_hparams_payload(path)
    if payload is None:
        raise FileNotFoundError(
            f"Required hparams file not found: {path}\n"
            f"  Run: python scripts/finetune/finetune_mu.py --dataset {dataset} --target {target}"
        )

    validate_tuning_partition(payload, dataset, target)
    ope, meta = _require_models(
        payload, path, mu_model_type, mu_model_type, dataset=dataset, target=target,
    )
    chosen_value = value_type
    if value_type == "auto":
        chosen_value = _value_type_for_payload(
            payload, path, mu_model_type, treatment_cost, required=require_leaf,
        )
    leaf = None
    if require_leaf:
        leaf = _require_dast_leaf(
            payload, path, dataset=dataset, target=target,
            value_type_dast=chosen_value, value_type_dams=chosen_value,
            mu_model_type=mu_model_type, treatment_cost=treatment_cost,
        )
    return str(path), ope, meta, leaf, chosen_value
