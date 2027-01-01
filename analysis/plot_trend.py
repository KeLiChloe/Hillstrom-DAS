"""
Trend plot across experiment pickles. Outputs PDFs + one combined plot_data.csv per figure directory.
Summary CSVs can be replotted without pickles using analysis/plot_from_csv.py.

Metrics (--metric):
  improvement   DAS_improvement_ratio from OPE scalars (dr, dm).
  advantage     DAS_advantage_ratio via STZ / STZ-VR (needs *_stz.pkl).
  both          improvement + advantage (default for sample/pilot sweeps).
  net_profit    DAS net-profit improvement vs comparators (needs *_stz.pkl).
  treatment_rate  Absolute treatment rate per algorithm (needs *_stz.pkl).

Treatment-cost sweeps (default when --metric omitted):
  gross/  dm + dr (AIPW) + stz + stz_vr  (all cost points).
  net/    net OPE + net STZ  (all cost points; x-axis includes c=0).

Sweep axis is inferred from --exp-dir:
  pilot_frac_*, sample_frac_*, or treatment_cost_* pickles.
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_ANALYSIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ANALYSIS_DIR.parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis.plot_algo_ranking import METHOD_SPECS, RATE_LABELS, plot_outcome_rate_ranks
from cohort_split import cohort_size, comparable_sample_splits, sample_sweep_fraction
from das_variants import DAS_ACTIONS
from evaluation import (
    evaluate_dr_net_from_impl,
    evaluate_ipw_net_from_impl,
)

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker
from scipy import stats

from stz import (
    STZ_VR,
    STZ_VR_net,
    STZ_basic,
    STZ_basic_many,
    STZ_basic_net,
    matched_action_value,
    net_profit_advantage,
    treatment_rate,
)
from improvement_ratio import das_improvement_ratio
from plot_style import (
        PREFERRED_ORDER,
        baseline_color,
        baseline_label,
        comparator_colors_by_label,
        to_rgba,
    )


def _pkl_load(path):
    """Load a pickle file regardless of whether it is gzip-compressed or not."""
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, gzip.BadGzipFile):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DAST_ALGO = "dast"  # algorithm compared against baselines (CI_plot.py)
DAST_LABEL = "DAST"
DAST_COLOR = "#EF660A99"
DEFAULT_EVAL_METHODS = ["dr", "dm"]
EVAL_PANELS = (
    ("dr", "AIPW"),
    ("dm", "Direct Method"),
    ("stz", "STZ (Matched-Action)"),
    ("stz_vr", "STZ-VR (Matched-Action-VR)"),
)
OPE_NET_EVAL_METHODS = ["dr_net", "dm_net"]
OPE_NET_FILE_NAMES = {
    "dr_net": "dr",
    "ipw_net": "ipw",
    "dm_net": "dm",
}

# Display names for figure titles (evaluation method).
EVAL_METHOD_TITLE = {
    "dr": "AIPW",
    "ipw": "IPW",
    "dm": "Direct Method",
    "dr_net": "AIPW (net)",
    "ipw_net": "IPW (net)",
    "dm_net": "Direct Method (net)",
    "stz": "Matched-Action",
    "stz_vr": "Matched-Action-VR",
}

# STZ variants plotted under --metric advantage / both.
STZ_VARIANTS = (
    ("stz", STZ_basic),
    ("stz_vr", STZ_VR),
)
NET_GAP_LABEL = "DAS net value gain per user"
NET_GAP_SUFFIX = "_net_gain_per_user"

STZ_NET_VARIANTS = (
    ("stz", STZ_basic_net),
    ("stz_vr", STZ_VR_net),
)

REQUESTED_BASELINES = [
    *DAS_ACTIONS,
    "kmeans",
    "kmeans_dams",
    "gmm",
    "gmm_dams",
    "clr",
    "clr_dams",
    "mst-dams",
    "mst",
    "causal_forest",
    "causal_forest_100",
    "causal_forest_1000",
    "t_learner",
    "s_learner",
    "x_learner",
    "dr_learner",
    "policytree",
    "uniform_mens_email",
    "uniform_womens_email",
    "uniform_control",
    "uniform_treatment",
    "uniform_no_email",
]

COMPARATOR_COLORS = comparator_colors_by_label()

SweepKind = Literal["pilot_frac", "sample_frac", "treatment_cost"]

# Loader base sizes used when *_stz.pkl cohort_size is unavailable.
# Criteo loaders use percent10=True → base is the 10% public slice.
_DATASET_BASE_N = {
    "hillstrom": 64_000,
    "criteo": 1_397_960,
    "lazada": cohort_size("lazada", 1.0),
}


@dataclass(frozen=True)
class SweepConfig:
    kind: SweepKind
    fixed_pilot_frac: float | None = None
    dataset: str | None = None
    # stored sweep value (pilot_frac / sample_frac) → plotted N
    n_by_x: tuple[tuple[float, int], ...] = ()

    @property
    def x_param(self) -> str:
        return self.kind

    @property
    def x_label(self) -> str:
        if self.kind == "treatment_cost":
            return r"Treatment cost $c$ ($\times 10^{-3}$)"
        if self.kind == "pilot_frac":
            return r"Pilot size $N$ ($\times 10^{3}$)"
        return r"Sample size $N$ ($\times 10^{3}$)"

    @property
    def out_stem_prefix(self) -> str:
        return self.kind

    def to_display_x(self, x_value: float) -> float:
        """Map stored sweep value → plotted x coordinate."""
        if self.kind == "treatment_cost":
            return float(x_value) * 1000.0
        for xv, n in self.n_by_x:
            if abs(xv - float(x_value)) < 1e-9:
                return float(n) / 1000.0
        raise KeyError(
            f"No cohort/pilot size N for stored {self.kind}={x_value!r}; "
            f"known={dict(self.n_by_x)}"
        )

    # Back-compat alias used by older call sites / notebooks.
    def to_display_pct(self, x_value: float) -> float:
        return self.to_display_x(x_value)

    def format_fixed_pilot_frac(self) -> str:
        if self.fixed_pilot_frac is None:
            return ""
        pct = self.fixed_pilot_frac * 100.0
        if abs(pct - round(pct)) < 1e-9:
            return f"{int(round(pct))}%"
        return f"{pct:g}%"

    def subtitle(self, n_sims: int) -> str:
        base = f"Each data point: mean ± 95% CI ({n_sims} runs)"
        if self.kind == "treatment_cost":
            return base
        if self.fixed_pilot_frac is not None:
            return f"{base}; fixed pilot fraction = {self.format_fixed_pilot_frac()}"
        return base


def algo_display_label(algo: str) -> str:
    if algo == DAST_ALGO:
        return DAST_LABEL
    return baseline_label(algo)


def configure_plot_style() -> None:
    sns.set_context("paper", font_scale=1.35)
    sns.set_style("ticks", {"axes.grid": True})
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "STIXGeneral",
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "axes.labelweight": "bold",
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9.5,
            "legend.title_fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
        }
    )


def safe_get_value(run: dict, algo: str, ev: str) -> float:
    """Missing algo/metric → NaN (partial backfills must not crash)."""
    x = run.get(algo)
    if not isinstance(x, dict):
        return float("nan")
    v = x.get(ev, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


_DEFAULT_OUTLIER_N_STD = 3.0
_DEFAULT_OUTLIER_IQR_K = 1.5
_DEFAULT_OUTLIER_METHOD = "nstd"
_MIN_LIFTS_FOR_OUTLIER_FILTER = 4


def _keeper_mask_n_std(
    values: np.ndarray,
    *,
    n_std: float,
) -> np.ndarray:
    """
    True = keep. Drop points with |x - mean| > n_std * sample_std.
    If sample_std = 0, use modified z-score with MAD and the same n_std.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < _MIN_LIFTS_FOR_OUTLIER_FILTER:
        return np.ones(n, dtype=bool)

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if std > 0:
        z = np.abs((values - mean) / std)
        return z <= n_std

    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad <= 0:
        return np.ones(n, dtype=bool)
    modified_z = 0.6745 * (values - med) / mad
    return np.abs(modified_z) <= n_std


def _keeper_mask_iqr(
    values: np.ndarray,
    *,
    iqr_k: float,
) -> np.ndarray:
    """
    True = keep. Tukey fences: Q1 - k*IQR <= x <= Q3 + k*IQR.
    If IQR = 0, keep all (no spread to define outliers).
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < _MIN_LIFTS_FOR_OUTLIER_FILTER:
        return np.ones(n, dtype=bool)

    q1 = float(np.percentile(values, 25))
    q3 = float(np.percentile(values, 75))
    iqr = q3 - q1
    if iqr <= 0:
        return np.ones(n, dtype=bool)

    low = q1 - iqr_k * iqr
    high = q3 + iqr_k * iqr
    return (values >= low) & (values <= high)


def apply_outlier_filter(
    df: pd.DataFrame,
    value_col: str,
    *,
    method: str = _DEFAULT_OUTLIER_METHOD,
    group_cols: tuple[str, ...] = ("x_value", "Baseline"),
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int]:
    """Drop outliers or trim observations from both tails within each group."""
    if df.empty:
        return df, 0
    n_before = len(df)
    kept = []
    for _, grp in df.groupby(list(group_cols), sort=False):
        vals = grp[value_col].to_numpy()
        if method == "nstd":
            mask = _keeper_mask_n_std(vals, n_std=n_std)
        elif method == "iqr":
            mask = _keeper_mask_iqr(vals, iqr_k=iqr_k)
        elif method == "trim":
            mask = np.ones(len(vals), dtype=bool)
            if trim_per_tail > 0 and len(vals) > 2 * trim_per_tail:
                order = np.argsort(vals, kind="stable")
                mask[order[:trim_per_tail]] = False
                mask[order[-trim_per_tail:]] = False
        else:
            raise ValueError(f"Unknown outlier method: {method!r}")
        kept.append(grp.iloc[mask])
    filtered = pd.concat(kept, ignore_index=True) if kept else df.iloc[0:0]
    return filtered, n_before - len(filtered)


def describe_tail_trim(trim_per_tail: int) -> str:
    unit = "run" if trim_per_tail == 1 else "runs"
    return f"{trim_per_tail} {unit} trimmed from each tail where at least {2 * trim_per_tail + 1} are available"


def filter_experiments_by_min_x(
    experiments: list[dict],
    min_x: float,
    *,
    sweep_kind: SweepKind,
) -> list[dict]:
    """Keep only experiments with x_value >= min_x (improvement + STZ)."""
    kept = [e for e in experiments if e["x_value"] >= min_x]
    if not kept:
        avail = sorted({e["x_value"] for e in experiments})
        raise RuntimeError(
            f"No experiments with {sweep_kind} >= {min_x:g} "
            f"(had {len(experiments)} pickle(s); available: {avail}). "
            f"Lower the cutoff with --min-pilot-frac {min(avail):g}."
        )
    if len(kept) < len(experiments):
        print(
            f"[INFO] min {sweep_kind} {min_x:g}: "
            f"kept {len(kept)}/{len(experiments)} experiment(s) "
            f"(improvement + STZ)"
        )
    return kept


def resolve_min_sweep_value(args: argparse.Namespace) -> float | None:
    if args.min_sweep_value is not None:
        return float(args.min_sweep_value)
    return None


def _is_main_pkl(path: Path) -> bool:
    return not path.stem.endswith("_stz")


def _resolve_stz_path(main_path: Path) -> Path:
    return main_path.with_name(main_path.stem + "_stz" + main_path.suffix)


def merge_stz_sidecars(experiments: list[dict], *, load_pkl=_pkl_load) -> int:
    """Attach implementation blocks from *_stz.pkl sidecars (by seed)."""
    merged = 0
    for exp in experiments:
        stz_path = _resolve_stz_path(Path(exp["path"]))
        if not stz_path.is_file():
            continue
        stz_data = load_pkl(stz_path)
        if stz_data.get("params", {}).get("data_split") != exp["params"].get("data_split"):
            raise ValueError(f"{stz_path}: data partition differs from the main checkpoint")
        impl_by_seed = {
            run["seed"]: run["implementation"]
            for run in stz_data.get("results", [])
            if isinstance(run, dict) and "implementation" in run
        }
        for run in exp["results"]:
            seed = run.get("seed")
            if seed in impl_by_seed and not run.get("_partial_group_result"):
                run["implementation"] = impl_by_seed[seed]
                merged += 1
    return merged


def detect_sweep_kind(exp_dir: Path) -> SweepKind:
    """Infer x-axis sweep from directory name or pickle filenames."""
    has_cost = bool(
        list(p for p in exp_dir.glob("treatment_cost_*.pkl") if _is_main_pkl(p))
    )
    has_sample = bool(
        list(p for p in exp_dir.glob("sample_frac_*.pkl") if _is_main_pkl(p))
    )
    has_pilot = bool(
        list(p for p in exp_dir.glob("pilot_frac_*.pkl") if _is_main_pkl(p))
    )

    if has_cost:
        return "treatment_cost"
    if has_pilot and not has_sample:
        return "pilot_frac"
    if has_sample and not has_pilot:
        return "sample_frac"

    # e.g. pilot_frac_with_fixed_0.1_sample_frac vs sample_frac_with_fixed_020_pilot
    dir_name = exp_dir.name.lower()
    if "treatment_cost" in dir_name:
        return "treatment_cost"
    if dir_name.startswith("pilot_frac"):
        return "pilot_frac"
    if dir_name.startswith("sample_frac"):
        return "sample_frac"

    path_lower = exp_dir.as_posix().lower()
    if "treatment_cost" in path_lower:
        return "treatment_cost"
    if "pilot_frac" in path_lower:
        return "pilot_frac"
    if "sample_frac" in path_lower:
        return "sample_frac"
    return "pilot_frac"


def discover_sweep_value(kind: SweepKind, path: Path, params: dict) -> float:
    if kind == "treatment_cost":
        if "treatment_cost" in params:
            return float(params["treatment_cost"])
        m = re.search(r"treatment_cost_(.+)$", path.stem)
        if m:
            return float(m.group(1).replace("p", "."))
        raise ValueError(f"Cannot infer treatment_cost from {path}")
    if kind == "sample_frac" and kind in params:
        return sample_sweep_fraction(params)
    if kind in params:
        return float(params[kind])
    # Allow half-percent tags: sample_frac_002.5.pkl → 0.025
    m = re.search(rf"{kind}_(\d+(?:\.\d+)?)", path.stem)
    if m:
        return float(m.group(1)) / 100.0
    raise ValueError(f"Cannot infer {kind} from {path}")


def _cohort_size_from_stz(main_path: Path, *, load_pkl=_pkl_load) -> int | None:
    """Read cohort_size from the first STZ sidecar implementation block."""
    stz_path = _resolve_stz_path(Path(main_path))
    if not stz_path.is_file():
        return None
    stz_data = load_pkl(stz_path)
    for run in stz_data.get("results", []):
        if not isinstance(run, dict):
            continue
        impl = run.get("implementation")
        if isinstance(impl, dict) and impl.get("cohort_size") is not None:
            return int(impl["cohort_size"])
    return None


def _cohort_size_from_params(params: dict) -> int:
    """Use recorded sample sizes. Only legacy checkpoints used the whole dataset."""
    if params.get("cohort_size") is not None:
        return int(params["cohort_size"])
    if params.get("data_split"):
        return int(params["data_split"]["experiment_rows"] * float(params["sample_frac"]))
    dataset = str(params.get("dataset", "")).lower()
    if dataset not in _DATASET_BASE_N:
        raise KeyError(
            f"Unknown dataset {dataset!r} for N fallback; "
            f"known={sorted(_DATASET_BASE_N)}"
        )
    sample_frac = float(params["sample_frac"])
    return int(_DATASET_BASE_N[dataset] * sample_frac)


def resolve_cohort_size(path: Path, params: dict, *, load_pkl=_pkl_load) -> int:
    n = _cohort_size_from_stz(path, load_pkl=load_pkl)
    if n is not None:
        if params.get("cohort_size") is not None and n != int(params["cohort_size"]):
            raise ValueError(f"{path}: inconsistent main and STZ cohort sizes")
        return n
    return _cohort_size_from_params(params)


def display_n_for_experiment(sweep_kind: SweepKind, exp: dict) -> int:
    """N plotted on the x-axis for one sweep point (unused for treatment_cost)."""
    if sweep_kind == "treatment_cost":
        return 0
    n_cohort = int(exp["n_cohort"])
    if sweep_kind == "sample_frac":
        return n_cohort
    # pilot_frac: show pilot size (fraction of the fixed cohort)
    return int(float(exp["x_value"]) * n_cohort)


def load_experiment_pkls(
    exp_dir: Path, min_sims: int, sweep_kind: SweepKind, *, load_pkl=_pkl_load
) -> tuple[list[dict], list[dict]]:
    if sweep_kind == "treatment_cost":
        pkls = sorted(
            p for p in exp_dir.glob("treatment_cost_*.pkl") if _is_main_pkl(p)
        )
    else:
        pkls = sorted(
            p for p in exp_dir.glob(f"{sweep_kind}_*.pkl") if _is_main_pkl(p)
        )
    if not pkls:
        pkls = sorted(p for p in exp_dir.glob("*.pkl") if _is_main_pkl(p))
    if not pkls:
        raise FileNotFoundError(f"No pickle files found in {exp_dir}")

    loaded: list[dict] = []
    incomplete: list[dict] = []
    for path in pkls:
        data = load_pkl(path)
        if not isinstance(data, dict) or "results" not in data:
            warnings.warn(f"Skipping {path.name}: unexpected format.")
            continue
        params = data.get("params", {})
        n_runs = len(data["results"])
        n_sim_expected = int(params.get("N_sim", 100))
        if n_runs < n_sim_expected:
            incomplete.append(
                {
                    "path": path,
                    "n_runs": n_runs,
                    "n_sim": n_sim_expected,
                }
            )
        if n_runs < min_sims:
            warnings.warn(
                f"Skipping {path.name}: only {n_runs} runs "
                f"(need >= {min_sims})."
            )
            continue
        x_value = discover_sweep_value(sweep_kind, path, params)
        n_cohort = resolve_cohort_size(path, params, load_pkl=load_pkl)
        exp = {
            "path": path,
            "x_value": x_value,
            "n_cohort": n_cohort,
            "params": params,
            "results": data["results"],
            "n_sims": n_runs,
            "partial_group_results": data.get("partial_group_results", 0),
        }
        exp["x_plot"] = display_n_for_experiment(sweep_kind, exp)
        loaded.append(exp)
    if not loaded:
        raise RuntimeError(
            f"No valid experiments in {exp_dir} (min_sims={min_sims})."
        )
    loaded.sort(key=lambda x: x["x_value"])
    return loaded, incomplete


def print_incomplete_pkl_warning(
    incomplete: list[dict], loaded: list[dict], min_sims: int
) -> None:
    """Report saved run counts for partial checkpoints."""
    if not incomplete:
        return
    loaded_paths = {exp["path"] for exp in loaded}
    print("\n" + "=" * 60)
    print("[INFO] Checkpoints with fewer than the requested runs:")
    for item in incomplete:
        path = item["path"]
        n_runs = item["n_runs"]
        n_sim = item["n_sim"]
        if path in loaded_paths:
            status = "used in plot"
        else:
            status = f"skipped (min_sims={min_sims})"
        print(f"  - {path.name}: {n_runs}/{n_sim}  ({status})")
    print("=" * 60)


def das_comparisons(experiments):
    """Use DAS variants as references only, never as comparison baselines."""
    keys = {key for exp in experiments for run in exp["results"] for key in run}
    references = (DAST_ALGO, *DAS_ACTIONS)
    comparators = [b for b in REQUESTED_BASELINES if b in keys and b not in references]
    if not comparators:
        return
    for ref in references:
        if ref not in keys:
            continue
        title = sweep_display_title(experiments)
        if ref != DAST_ALGO:
            title += " · " + baseline_label(ref)
        yield ref, comparators, title


def discover_baselines(results_list: list[dict], das_algo: str = DAST_ALGO) -> list[str]:
    all_keys: set[str] = set()
    for run in results_list:
        if isinstance(run, dict):
            all_keys |= set(run.keys())
    if das_algo not in all_keys:
        raise KeyError(
            f"DAST algorithm '{das_algo}' not found. Example keys: "
            f"{sorted(all_keys)[:20]}"
        )
    return [b for b in REQUESTED_BASELINES if b in all_keys and b != das_algo]


def compute_stz_records(
    results_list: list[dict],
    baselines: list[str],
    das_algo: str = DAST_ALGO,
    *,
    stz_fn=STZ_VR,
    treatment_cost: float | None = None,
) -> pd.DataFrame:
    """Per-run STZ advantage for every (DAST, comparator) pair."""
    records = []
    for i, run in enumerate(results_list):
        if treatment_cost is not None:
            advantages = ((b, stz_fn(run, das_algo, b, float(treatment_cost))) for b in baselines)
        elif stz_fn is STZ_basic:
            advantages = STZ_basic_many(run, das_algo, baselines)
        else:
            advantages = ((b, stz_fn(run, das_algo, b)) for b in baselines)
        for b, adv in advantages:
            if not np.isfinite(adv):
                continue
            records.append(
                {
                    "Run": i,
                    "Baseline": b,
                    "Baseline_Label": baseline_label(b),
                    "Advantage": float(adv),
                }
            )
    return pd.DataFrame(records)


def _minimum_pair_count(frame, min_sims):
    if min_sims > 1 and not frame.empty:
        return frame[frame.groupby("Baseline")["Run"].transform("size") >= min_sims]
    return frame


def summarize_stz_by_sweep(
    experiments: list[dict],
    baselines: list[str],
    das_algo: str = DAST_ALGO,
    *,
    stz_fn=STZ_VR,
    net_stz: bool = False,
    min_sims: int = 1,
    filter_outliers: bool = False,
    outlier_method: str = _DEFAULT_OUTLIER_METHOD,
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int, int]:
    """Mean ± 95% CI of STZ advantage across runs, one row per (x_value, comparator)."""
    parts: list[pd.DataFrame] = []
    for exp in experiments:
        tc = float(exp["params"]["treatment_cost"]) if net_stz else None
        df = compute_stz_records(
            exp["results"],
            baselines,
            das_algo=das_algo,
            stz_fn=stz_fn,
            treatment_cost=tc,
        )
        df = _minimum_pair_count(df, min_sims)
        if df.empty:
            continue
        df = df.copy()
        df["x_value"] = exp["x_value"]
        df["n_sims_file"] = exp["n_sims"]
        parts.append(df)

    if not parts:
        return pd.DataFrame(), 0, 0

    combined = pd.concat(parts, ignore_index=True)
    n_filtered = 0
    if filter_outliers:
        combined, n_filtered = apply_outlier_filter(
            combined,
            "Advantage",
            method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
    n_kept_total = len(combined)

    rows = []
    for exp in experiments:
        xv = exp["x_value"]
        slice_x = combined[combined["x_value"] == xv]
        if slice_x.empty:
            continue
        for b in baselines:
            label = baseline_label(b)
            sub = slice_x[slice_x["Baseline"] == b]["Advantage"]
            if sub.empty:
                continue
            n = len(sub)
            mean = float(sub.mean())
            ci = float(sub.sem() * stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
            rows.append(
                {
                    "x_value": xv,
                    "Baseline": b,
                    "Baseline_Label": label,
                    "Mean": mean,
                    "CI": ci,
                    "N": n,
                    "n_sims_file": exp["n_sims"],
                }
            )
    return pd.DataFrame(rows), n_kept_total, n_filtered


def compute_lift_records(
    results_list: list[dict],
    baselines: list[str],
    eval_method: str,
    das_algo: str = DAST_ALGO,
) -> pd.DataFrame:
    """Build per-run lift records for one sweep pickle."""
    records = []
    for i, run in enumerate(results_list):
        vt = safe_get_value(run, das_algo, eval_method)
        if not np.isfinite(vt):
            continue
        for b in baselines:
            vb = safe_get_value(run, b, eval_method)
            if not np.isfinite(vb):
                continue
            lift = das_improvement_ratio(vt, vb)
            if not np.isfinite(lift):
                continue
            records.append(
                {
                    "Run": i,
                    "Baseline": b,
                    "Baseline_Label": baseline_label(b),
                    "Lift": float(lift),
                }
            )
    return pd.DataFrame(records)


def mean_lift_across_methods(lifts_by_method):
    """Average method means and cluster the confidence interval by seed."""
    means = [lifts.mean() for lifts in lifts_by_method]
    mean = float(np.mean(means))
    min_runs = min(map(len, lifts_by_method))
    half_width = np.nan
    if min_runs > 1:
        centered = [
            (lifts - cell_mean) / (len(means) * np.sqrt(len(lifts) * (len(lifts) - 1)))
            for lifts, cell_mean in zip(lifts_by_method, means)
        ]
        contributions = pd.concat(centered, axis=1).sum(axis=1)
        half_width = stats.t.ppf(0.975, min_runs - 1) * np.linalg.norm(contributions)
    return mean, half_width, min_runs


def plot_mean_evaluation_lift(experiment, comparisons, fig_dir, title, *,
                              method_specs, remove_extreme: int = 0, min_sims: int = 1):
    """Plot mean paired lift with equal weight per evaluation method at one sample size."""
    methods = dict(method_specs)
    panels = []
    runs = experiment["results"]
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds within a sample size")
    for ref, comparators, _ in comparisons:
        groups = []
        for method in methods:
            if method == "stz_vr":
                frame = compute_stz_records(runs, comparators, das_algo=ref, stz_fn=STZ_VR)
                frame = frame.rename(columns={"Advantage": "Lift"})
            else:
                frame = compute_lift_records(runs, comparators, method, das_algo=ref)
            frame = _minimum_pair_count(frame, min_sims)
            if not frame.empty and remove_extreme:
                frame, _ = apply_outlier_filter(
                    frame, "Lift", method="trim", group_cols=("Baseline",), trim_per_tail=remove_extreme,
                )
            groups.append({} if frame.empty else {
                key: group.set_index(group["Run"].map(seeds.__getitem__))["Lift"]
                for key, group in frame.groupby("Baseline")
            })
        rows = {}
        for comparator in comparators:
            if any(comparator not in group for group in groups):
                continue
            lifts_by_cell = [group[comparator] for group in groups]
            mean, half_width, _ = mean_lift_across_methods(lifts_by_cell)
            rows[comparator] = (mean, half_width)
        if rows:
            panels.append((ref, rows))
    if not panels:
        return

    comparators = list(dict.fromkeys(comparator for _, rows in panels for comparator in rows))
    height = max(4.6, 0.60 * len(comparators) + 2.25)
    fig, axes = plt.subplots(
        1, len(panels), sharex=True, sharey=True, squeeze=False, layout="constrained",
        figsize=(max(8.5, 3.8 * len(panels) + 1.8), height),
    )
    fig.get_layout_engine().set(rect=(0, 0.025, 1, 0.975 - 1.04 / height))
    for ax, (ref, rows) in zip(axes[0], panels):
        ax.axvline(0, color="0.5", linewidth=1)
        ax.set_title(baseline_label(ref))
        for row, comparator in enumerate(comparators):
            if comparator not in rows:
                continue
            mean, half_width = rows[comparator]
            ax.errorbar(mean, row, xerr=half_width if np.isfinite(half_width) else None,
                        fmt="o", color=baseline_color(comparator), capsize=3)
            ax.annotate(f"{mean:+.2f}", (mean, row), xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=15)
        ax.grid(False, axis="y")
        ax.margins(x=0.16)
    axes[0, 0].set_yticks(range(len(comparators)), [baseline_label(c) for c in comparators], fontsize=17)
    axes[0, 0].set_ylim(len(comparators) - 0.5, -0.9)
    size = experiment["n_cohort"]
    method_note = ", ".join(methods.values())
    params = experiment["params"]
    dataset, outcome = format_plot_title(params).split(" – ", 1)
    fig.text(0.5, 1 - 0.12 / height, f"Mean DAS improvement ratio on {dataset} {outcome.lower()}",
             ha="center", va="top", fontsize=22, fontweight="bold")
    if model := params.get("mu_model_type"):
        folds = params.get("mu_crossfit_folds")
        model_note = f" ({folds}-fold cross-fit)" if folds else ""
        fig.text(0.5, 1 - 0.49 / height, f"μ = {model}{model_note}",
                 ha="center", va="top", fontsize=15)
    fig.text(0.5, 1 - 0.78 / height, f"Largest sample size (N = {size:,}) · Averaged across {method_note}",
             ha="center", va="top", fontsize=12)
    fig.supxlabel("DAS improvement ratio (%)", fontsize=17, fontweight="bold")
    notes = []
    if "Partial results" in title:
        notes.append("Partial results.")
    if (params.get("data_split") or {}).get("includes_tuning_rows"):
        notes.append("Full-cohort tier includes tuning rows.")
    if any(np.isfinite(ci) for _, rows in panels for _, ci in rows.values()):
        notes.append("Bars show approximate 95% CIs clustered by seed.")
    if notes:
        fig.text(0.99, 0.01, " ".join(notes), ha="right", fontsize=8)
    output = fig_dir / "mean_improvement_ratio_across_methods.pdf"
    fig.savefig(output, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def compute_net_ope_value(
    run: dict,
    algo: str,
    eval_method: str,
    treatment_cost: float,
) -> float:
    """Net OPE scalar for one run, computed offline (no extra pkl fields)."""
    method = str(eval_method).lower()
    if method not in ("dm_net", "dr_net", "ipw_net"):
        return float("nan")
    c = float(treatment_cost)
    gross = safe_get_value(run, algo, method.removesuffix("_net"))
    if np.isfinite(gross):
        if c == 0:
            return gross
        rate = treatment_rate(run, algo)
        if np.isfinite(rate):
            return gross - c * rate
    if method == "dm_net":
        return float("nan")

    # Older result rows may lack the saved gross value.
    impl = run.get("implementation")
    if impl is None:
        return float("nan")
    try:
        if method == "dr_net":
            if impl.get("mu_impl") is None:
                return float("nan")
            return float(
                evaluate_dr_net_from_impl(impl, algo, c)["value_mean"]
            )
        if method == "ipw_net":
            return float(
                evaluate_ipw_net_from_impl(impl, algo, c)["value_mean"]
            )
    except (KeyError, ValueError):
        return float("nan")
    return float("nan")


def compute_net_gain_records(
    results_list: list[dict],
    baselines: list[str],
    eval_method: str,
    treatment_cost: float,
    das_algo: str = DAST_ALGO,
) -> pd.DataFrame:
    """Per-run DAS net value gain per user, computed offline."""
    records = []
    for i, run in enumerate(results_list):
        vt = compute_net_ope_value(run, das_algo, eval_method, treatment_cost)
        if not np.isfinite(vt):
            continue
        for b in baselines:
            vb = compute_net_ope_value(run, b, eval_method, treatment_cost)
            if not np.isfinite(vb):
                continue
            lift = vt - vb
            if not np.isfinite(lift):
                continue
            records.append(
                {
                    "Run": i,
                    "Baseline": b,
                    "Baseline_Label": baseline_label(b),
                    "Lift": float(lift),
                }
            )
    return pd.DataFrame(records)


def summarize_net_ope_by_sweep(
    experiments: list[dict],
    baselines: list[str],
    eval_method: str,
    das_algo: str = DAST_ALGO,
    *,
    filter_outliers: bool = False,
    outlier_method: str = _DEFAULT_OUTLIER_METHOD,
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int, int]:
    """Like summarize_by_sweep, but net OPE is derived offline at plot time."""
    parts: list[pd.DataFrame] = []
    for exp in experiments:
        cost = float(exp["params"]["treatment_cost"])
        df = compute_net_gain_records(
            exp["results"],
            baselines,
            eval_method,
            cost,
            das_algo=das_algo,
        )
        if df.empty:
            continue
        df = df.copy()
        df["x_value"] = exp["x_value"]
        df["n_sims_file"] = exp["n_sims"]
        parts.append(df)

    if not parts:
        return pd.DataFrame(), 0, 0

    combined = pd.concat(parts, ignore_index=True)
    n_filtered = 0
    if filter_outliers:
        combined, n_filtered = apply_outlier_filter(
            combined,
            "Lift",
            method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
    n_kept_total = len(combined)

    rows = []
    for exp in experiments:
        xv = exp["x_value"]
        slice_x = combined[combined["x_value"] == xv]
        if slice_x.empty:
            continue
        for b in baselines:
            label = baseline_label(b)
            sub = slice_x[slice_x["Baseline"] == b]["Lift"]
            if sub.empty:
                continue
            n = len(sub)
            mean = float(sub.mean())
            if n > 1:
                sem = float(sub.sem())
                ci = float(sem * stats.t.ppf(0.975, n - 1))
            else:
                ci = 0.0
            rows.append(
                {
                    "x_value": xv,
                    "Baseline": b,
                    "Baseline_Label": label,
                    "Mean": mean,
                    "CI": ci,
                    "N": n,
                    "n_sims_file": exp["n_sims"],
                }
            )
    return pd.DataFrame(rows), n_kept_total, n_filtered


def summarize_by_sweep(
    experiments: list[dict],
    baselines: list[str],
    eval_method: str,
    das_algo: str = DAST_ALGO,
    *,
    min_sims: int = 1,
    filter_outliers: bool = False,
    outlier_method: str = _DEFAULT_OUTLIER_METHOD,
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int, int]:
    parts: list[pd.DataFrame] = []
    for exp in experiments:
        df = compute_lift_records(
            exp["results"],
            baselines,
            eval_method,
            das_algo=das_algo,
        )
        df = _minimum_pair_count(df, min_sims)
        if df.empty:
            continue
        df = df.copy()
        df["x_value"] = exp["x_value"]
        df["n_sims_file"] = exp["n_sims"]
        parts.append(df)

    if not parts:
        return pd.DataFrame(), 0, 0

    combined = pd.concat(parts, ignore_index=True)
    n_before = len(combined)
    n_filtered = 0
    if filter_outliers:
        combined, n_filtered = apply_outlier_filter(
            combined,
            "Lift",
            method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
    n_kept_total = len(combined)

    rows = []
    for exp in experiments:
        xv = exp["x_value"]
        slice_x = combined[combined["x_value"] == xv]
        if slice_x.empty:
            continue
        for b in baselines:
            label = baseline_label(b)
            sub = slice_x[slice_x["Baseline"] == b]["Lift"]
            if sub.empty:
                continue
            n = len(sub)
            mean = float(sub.mean())
            if n > 1:
                sem = float(sub.sem())
                ci = float(sem * stats.t.ppf(0.975, n - 1))
            else:
                ci = 0.0
            rows.append(
                {
                    "x_value": xv,
                    "Baseline": b,
                    "Baseline_Label": label,
                    "Mean": mean,
                    "CI": ci,
                    "N": n,
                    "n_sims_file": exp["n_sims"],
                }
            )
    return pd.DataFrame(rows), n_kept_total, n_filtered


def compute_net_profit_records(
    results_list: list[dict],
    baselines: list[str],
    treatment_cost: float,
    das_algo: str = DAST_ALGO,
) -> pd.DataFrame:
    """Per-run net-profit improvement (DAST vs comparator) at one cost level."""
    records = []
    for i, run in enumerate(results_list):
        for b in baselines:
            adv = net_profit_advantage(run, das_algo, b, treatment_cost)
            if not np.isfinite(adv):
                continue
            records.append(
                {
                    "Run": i,
                    "Baseline": b,
                    "Baseline_Label": baseline_label(b),
                    "NetProfitLift": float(adv),
                }
            )
    return pd.DataFrame(records)


def summarize_net_profit_by_sweep(
    experiments: list[dict],
    baselines: list[str],
    das_algo: str = DAST_ALGO,
    *,
    filter_outliers: bool = False,
    outlier_method: str = _DEFAULT_OUTLIER_METHOD,
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int, int]:
    """Mean ± 95% CI of net-profit improvement across runs."""
    parts: list[pd.DataFrame] = []
    for exp in experiments:
        cost = float(exp["params"]["treatment_cost"])
        df = compute_net_profit_records(
            exp["results"], baselines, cost, das_algo=das_algo
        )
        if df.empty:
            continue
        df = df.copy()
        df["x_value"] = exp["x_value"]
        df["n_sims_file"] = exp["n_sims"]
        parts.append(df)

    if not parts:
        return pd.DataFrame(), 0, 0

    combined = pd.concat(parts, ignore_index=True)
    n_filtered = 0
    if filter_outliers:
        combined, n_filtered = apply_outlier_filter(
            combined,
            "NetProfitLift",
            method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
    n_kept_total = len(combined)

    rows = []
    for exp in experiments:
        xv = exp["x_value"]
        slice_x = combined[combined["x_value"] == xv]
        if slice_x.empty:
            continue
        for b in baselines:
            label = baseline_label(b)
            sub = slice_x[slice_x["Baseline"] == b]["NetProfitLift"]
            if sub.empty:
                continue
            n = len(sub)
            mean = float(sub.mean())
            ci = float(sub.sem() * stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
            rows.append(
                {
                    "x_value": xv,
                    "Baseline": b,
                    "Baseline_Label": label,
                    "Mean": mean,
                    "CI": ci,
                    "N": n,
                    "n_sims_file": exp["n_sims"],
                }
            )
    return pd.DataFrame(rows), n_kept_total, n_filtered


def compute_treatment_rate_records(
    results_list: list[dict],
    algos: list[str],
) -> pd.DataFrame:
    """Per-run treatment rate (fraction treated) for each algorithm."""
    records = []
    for i, run in enumerate(results_list):
        for algo in algos:
            rate = treatment_rate(run, algo)
            if not np.isfinite(rate):
                continue
            records.append(
                {
                    "Run": i,
                    "Algo": algo,
                    "Algo_Label": algo_display_label(algo),
                    "TreatmentRate": float(rate) * 100.0,
                }
            )
    return pd.DataFrame(records)


def summarize_treatment_rate_by_sweep(
    experiments: list[dict],
    algos: list[str],
    *,
    filter_outliers: bool = False,
    outlier_method: str = _DEFAULT_OUTLIER_METHOD,
    trim_per_tail: int = 1,
    n_std: float = _DEFAULT_OUTLIER_N_STD,
    iqr_k: float = _DEFAULT_OUTLIER_IQR_K,
) -> tuple[pd.DataFrame, int, int]:
    """Mean ± 95% CI of treatment rate (%) per algorithm and sweep point."""
    parts: list[pd.DataFrame] = []
    for exp in experiments:
        df = compute_treatment_rate_records(exp["results"], algos)
        if df.empty:
            continue
        df = df.copy()
        df["x_value"] = exp["x_value"]
        df["n_sims_file"] = exp["n_sims"]
        parts.append(df)

    if not parts:
        return pd.DataFrame(), 0, 0

    combined = pd.concat(parts, ignore_index=True)
    n_filtered = 0
    if filter_outliers:
        combined, n_filtered = apply_outlier_filter(
            combined,
            "TreatmentRate",
            method=outlier_method,
            trim_per_tail=trim_per_tail,
            group_cols=("x_value", "Algo"),
            n_std=n_std,
            iqr_k=iqr_k,
        )
    n_kept_total = len(combined)

    rows = []
    for exp in experiments:
        xv = exp["x_value"]
        slice_x = combined[combined["x_value"] == xv]
        if slice_x.empty:
            continue
        for algo in algos:
            label = algo_display_label(algo)
            sub = slice_x[slice_x["Algo"] == algo]["TreatmentRate"]
            if sub.empty:
                continue
            n = len(sub)
            mean = float(sub.mean())
            ci = float(sub.sem() * stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
            rows.append(
                {
                    "x_value": xv,
                    "Algo": algo,
                    "Algo_Label": label,
                    "Mean": mean,
                    "CI": ci,
                    "N": n,
                    "n_sims_file": exp["n_sims"],
                }
            )
    return pd.DataFrame(rows), n_kept_total, n_filtered


def ordered_labels(labels: list[str]) -> list[str]:
    ordered = [x for x in PREFERRED_ORDER if x in labels]
    ordered += [x for x in sorted(labels) if x not in set(ordered)]
    return ordered


def format_plot_title(params: dict) -> str:
    """Title uses dataset + outcome metric (params['target_col']), e.g. conversion."""
    dataset = str(params.get("dataset", "unknown")).replace("_", " ").title()
    target_metric = str(params.get("target_col", "unknown")).replace("_", " ").title()
    return f"{dataset} – {target_metric}"


def comparison_slug(params: dict, das_algo: str) -> str:
    slug = format_plot_title(params).lower().replace(" – ", "_").replace(" ", "_")
    return slug if das_algo == DAST_ALGO else f"{slug}_{das_algo}"


def experiment_display_title(params: dict) -> str:
    title = format_plot_title(params)
    if params.get("data_split") and params.get("mu_model_type"):
        title += f" · μ = {params['mu_model_type']}"
        if params.get("mu_crossfit_folds"):
            title += f" ({params['mu_crossfit_folds']}-fold cross-fit)"
    if (params.get("data_split") or {}).get("includes_tuning_rows"):
        title += " · Full cohort (includes tuning rows)"
    return title


def sweep_display_title(experiments):
    title = experiment_display_title(experiments[0]["params"])
    if any((exp["params"].get("data_split") or {}).get("includes_tuning_rows") for exp in experiments):
        if not (experiments[0]["params"].get("data_split") or {}).get("includes_tuning_rows"):
            title += "\n64k tier includes tuning rows"
    return title


def eval_method_title(eval_method: str) -> str:
    """Human-readable evaluation method for plot titles."""
    key = str(eval_method).lower()
    if key in EVAL_METHOD_TITLE:
        return EVAL_METHOD_TITLE[key]
    return str(eval_method).replace("_", " ")


_CSV_NAMES = {
    "metric": "evaluation_method",
    "Baseline": "comparator", "Baseline_Label": "comparator_label",
    "Algo": "algorithm", "Algo_Label": "algorithm_label",
    "Mean": "mean_pct", "CI": "ci_half_width_pct",
    "CI_low": "ci_lower_pct", "CI_high": "ci_upper_pct",
    "N": "n_simulations", "sweep_kind": "sweep_parameter",
}


_NET_CSV_NAMES = {
    "Mean": "mean_net_gain_per_user", "CI": "ci_half_width_net_gain_per_user",
    "CI_low": "ci_lower_net_gain_per_user", "CI_high": "ci_upper_net_gain_per_user",
}


def read_plot_csv(path):
    """Read both the readable archive schema and legacy plot CSVs."""
    frame = pd.read_csv(path, float_precision="round_trip")
    if "evaluation_method" not in frame:
        return frame
    column_names = {v: k for names in (_CSV_NAMES, _NET_CSV_NAMES) for k, v in names.items()}
    frame = frame.rename(columns=column_names)
    kind = str(frame["sweep_kind"].iloc[0])
    frame["x_value"] = frame[kind]
    if kind == "treatment_cost":
        frame["x_display"] = frame[kind] * 1000.0
    else:
        size_column = "sample_size" if kind == "sample_frac" else "pilot_size"
        frame["x_display"] = frame[size_column] / 1000.0
    frame["n_sims_requested"] = frame.groupby("figure_stem")["N"].transform("max")
    return frame


def _readable_plot_data(frame, *, net_gap=False):
    """Use explicit names and actual customer counts instead of axis scaling."""
    kind = str(frame["sweep_kind"].iloc[0])
    names = _CSV_NAMES | (_NET_CSV_NAMES if net_gap else {})
    output = frame.rename(columns=names).copy()
    output[kind] = frame["x_value"].round(12)
    dimensions = [kind]
    if kind != "treatment_cost":
        size_column = "sample_size" if kind == "sample_frac" else "pilot_size"
        output[size_column] = (frame["x_display"] * 1000).round().astype(int)
        dimensions.append(size_column)
    output["fixed_pilot_frac"] = frame["fixed_pilot_frac"].round(12)
    algorithm_columns = [name for name in
                         ("comparator", "comparator_label", "algorithm", "algorithm_label")
                         if name in output]
    columns = (["evaluation_method"] + algorithm_columns + dimensions
               + [names[key] for key in ("Mean", "CI", "CI_low", "CI_high")]
               + ["n_simulations", "sweep_parameter", "fixed_pilot_frac", "dataset",
                  "plot_title", "figure_stem"])
    return output[columns]


def _save_plot_csv(stats_df, fig_dir, out_stem, sweep, title, n_sims, metric, *, net_gap=False):
    """Keep all figures' readable plotted summaries in one CSV per directory."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = stats_df.copy()
    summary["CI_low"] = summary["Mean"] - summary["CI"]
    summary["CI_high"] = summary["Mean"] + summary["CI"]
    summary["figure_stem"] = out_stem
    summary["x_display"] = summary["x_value"].map(sweep.to_display_x)
    summary["sweep_kind"] = sweep.kind
    summary["fixed_pilot_frac"] = sweep.fixed_pilot_frac
    summary["dataset"] = sweep.dataset
    summary["plot_title"] = title
    summary["metric"] = metric
    path = fig_dir / "plot_data.csv"
    if path.exists():
        previous = read_plot_csv(path)
        previous = previous.loc[previous["figure_stem"] != out_stem]
        if net_gap:
            previous = previous.loc[previous["metric"].str.endswith(NET_GAP_SUFFIX, na=False)]
        summary = pd.concat([previous, summary], ignore_index=True)
    summary = _readable_plot_data(summary, net_gap=net_gap)
    temporary = path.with_suffix(".csv.tmp")
    # Python's shortest float representation preserves precision without padded tails.
    summary.to_csv(temporary, index=False, float_format=lambda value: str(value))
    temporary.replace(path)


def _save_fig(fig, fig_dir: Path, out_stem: str, *, layout_rect=None) -> None:
    """Save a vector PDF only."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=layout_rect)
    out_path = fig_dir / f"{out_stem}.pdf"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _set_improvement_ylim(ax, zero_gap: float = 0.12) -> None:
    """Put zero 12% above the bottom across metrics, retaining all CI bands."""
    _, upper = ax.get_ylim()
    upper = max(float(upper) + 5.0, 1.0)
    data_lower = min(float(ax.dataLim.ymin), 0.0)
    # Expand both bounds if needed, rather than clipping a negative CI band.
    lower_with_padding = data_lower - 0.02 * (upper - data_lower)
    upper = max(upper, -lower_with_padding * (1.0 - zero_gap) / zero_gap)
    ax.set_ylim(-upper * zero_gap / (1.0 - zero_gap), upper)


def _title_with_eval_suffix(base: str, eval_label: str) -> str:
    """Append (eval_label) only when the label is non-empty."""
    label = str(eval_label).strip()
    return f"{base} ({label})" if label else base


def assert_consistent_experiment_meta(
    experiments: list[dict], sweep_kind: SweepKind
) -> tuple[dict, SweepConfig]:
    """Ensure pickles share dataset/target; build sweep config (fixed pilot for sample_frac)."""
    ref = experiments[0]["params"]
    dataset = ref.get("dataset")
    target_col = ref.get("target_col")
    fixed_pilot: float | None = None

    fixed_sample: float | None = None
    if sweep_kind == "sample_frac":
        if "pilot_frac" not in ref:
            raise ValueError("sample_frac sweep requires pilot_frac in params.")
        fixed_pilot = float(ref["pilot_frac"])
    elif sweep_kind == "pilot_frac":
        if "sample_frac" not in ref:
            raise ValueError("pilot_frac sweep requires sample_frac in params.")
        fixed_sample = float(ref["sample_frac"])
    elif sweep_kind == "treatment_cost":
        if "sample_frac" not in ref or "pilot_frac" not in ref:
            raise ValueError(
                "treatment_cost sweep requires sample_frac and pilot_frac in params."
            )
        fixed_sample = float(ref["sample_frac"])
        fixed_pilot = float(ref["pilot_frac"])

    for exp in experiments[1:]:
        p = exp["params"]
        first, second = ref.get("data_split"), p.get("data_split")
        compatible = comparable_sample_splits(first, second) if sweep_kind == "sample_frac" else first == second
        if not compatible:
            raise ValueError("Cannot combine different data partitions in one sweep.")
        if ref.get("data_split"):
            for key in ("mu_model_type", "mu_crossfit_folds", "dams_mu_protocol",
                        "dams_inner_crossfit_folds", "standardize_clusters", "ALGO_LIST"):
                if p.get(key) != ref.get(key):
                    raise ValueError(f"Inconsistent {key} in {exp['path'].name}; check the sweep folder.")
        if p.get("dataset") != dataset or p.get("target_col") != target_col:
            raise ValueError(
                f"Inconsistent metadata in {exp['path'].name}: "
                f"expected dataset={dataset!r}, target_col={target_col!r}, "
                f"got dataset={p.get('dataset')!r}, target_col={p.get('target_col')!r}."
            )
        if sweep_kind == "sample_frac":
            if float(p.get("pilot_frac", -1)) != fixed_pilot:
                raise ValueError(
                    f"Inconsistent pilot_frac in {exp['path'].name}: "
                    f"expected {fixed_pilot!r}, got {p.get('pilot_frac')!r}."
                )
        elif sweep_kind == "pilot_frac" and fixed_sample is not None:
            if float(p.get("sample_frac", -1)) != fixed_sample:
                raise ValueError(
                    f"Inconsistent sample_frac in {exp['path'].name}: "
                    f"expected {fixed_sample!r}, got {p.get('sample_frac')!r}."
                )
        elif sweep_kind == "treatment_cost":
            if float(p.get("sample_frac", -1)) != fixed_sample:
                raise ValueError(
                    f"Inconsistent sample_frac in {exp['path'].name}: "
                    f"expected {fixed_sample!r}, got {p.get('sample_frac')!r}."
                )
            if float(p.get("pilot_frac", -1)) != fixed_pilot:
                raise ValueError(
                    f"Inconsistent pilot_frac in {exp['path'].name}: "
                    f"expected {fixed_pilot!r}, got {p.get('pilot_frac')!r}."
                )

    n_by_x = tuple(
        (float(exp["x_value"]), int(exp["x_plot"])) for exp in experiments
    )
    sweep = SweepConfig(
        kind=sweep_kind,
        fixed_pilot_frac=fixed_pilot,
        dataset=str(dataset) if dataset is not None else None,
        n_by_x=n_by_x,
    )
    return ref, sweep


def _format_n_tick(value: float, _pos=None) -> str:
    """Sample-size ticks in thousands (K)."""
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _format_cost_tick(value: float, _pos=None) -> str:
    """Treatment-cost ticks (stored c × 10³)."""
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}"
    return f"{value:g}"


def _x_tick_formatter(sweep: SweepConfig):
    if sweep.kind == "treatment_cost":
        return _format_cost_tick
    return _format_n_tick


def _plot_mean_with_ci_band(
    ax,
    x,
    y,
    yerr,
    *,
    color,
    label: str,
    linewidth: float = 1.4,
    zorder: int = 3,
    markersize: float = 3.5,
) -> None:
    """Mean line with a shaded ±CI band (symmetric half-width)."""
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)
    # Drop embedded alpha so the band stays visible (line colors are #RRGGBBAA).
    band = mcolors.to_rgb(color)
    ax.fill_between(
        x,
        y - yerr,
        y + yerr,
        color=band,
        alpha=0.10,
        linewidth=0,
        zorder=max(zorder - 1, 1),
    )
    ax.plot(
        x,
        y,
        "-o",
        color=color,
        markersize=markersize,
        markerfacecolor=color,
        markeredgecolor=color,
        markeredgewidth=0.6,
        linewidth=linewidth,
        label=label,
        zorder=zorder,
    )


def plot_treatment_rate_trend(
    stats_df: pd.DataFrame,
    *,
    dataset_target: str,
    sweep: SweepConfig,
    n_sims: int,
    out_stem: str,
    fig_dir: Path,
) -> None:
    """Absolute treatment rate (%) vs sweep axis."""
    other_labels = ordered_labels(
        [
            algo_display_label(a)
            for a in stats_df["Algo"].unique()
            if a != DAST_ALGO
        ]
    )
    labels = [DAST_LABEL] + [lb for lb in other_labels if lb != DAST_LABEL]
    x_vals = sorted(stats_df["x_value"].unique())
    x_n = [sweep.to_display_x(x) for x in x_vals]

    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    for label in labels:
        sub = stats_df[stats_df["Algo_Label"] == label].sort_values("x_value")
        if sub.empty:
            continue
        if label == DAST_LABEL:
            color = to_rgba(DAST_COLOR)
            zorder = 4
            linewidth = 2.0
        else:
            color = to_rgba(COMPARATOR_COLORS.get(label, "#333333AF"))
            zorder = 3
            linewidth = 1.4
        x = np.array([sweep.to_display_x(v) for v in sub["x_value"].values])
        y = sub["Mean"].values
        yerr = sub["CI"].values
        _plot_mean_with_ci_band(
            ax,
            x,
            y,
            yerr,
            color=color,
            label=label,
            linewidth=linewidth,
            zorder=zorder,
        )

    ax.set_xlabel(sweep.x_label, fontweight="bold", labelpad=8)
    ax.set_ylabel("Treatment rate (%)", fontweight="bold", labelpad=8)
    ax.set_title(
        f"Treatment rate on {dataset_target}",
        fontweight="bold",
        fontsize=13,
        pad=20,
    )
    ax.text(
        0.5,
        1.01,
        sweep.subtitle(n_sims),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
    )

    ax.set_xticks(x_n)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_x_tick_formatter(sweep)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    ax.set_axisbelow(True)
    ax.grid(True, axis="both", linestyle=":", linewidth=0.5, alpha=0.55)
    sns.despine(ax=ax, top=True, right=True)

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=3,
        frameon=True,
        framealpha=0.92,
        edgecolor="#D0D0D0",
        fancybox=False,
        fontsize=7,
        title="Algorithm",
        title_fontsize=8,
        borderpad=0.25,
        labelspacing=0.25,
        columnspacing=0.55,
        handletextpad=0.25,
        handlelength=0.9,
        markerscale=0.8,
    )

    _save_plot_csv(stats_df, fig_dir, out_stem, sweep, dataset_target, n_sims, "treatment_rate")
    _save_fig(fig, fig_dir, out_stem)


def plot_net_profit_trend(
    stats_df: pd.DataFrame,
    *,
    dataset_target: str,
    sweep: SweepConfig,
    n_sims: int,
    out_stem: str,
    fig_dir: Path,
) -> None:
    """Net-profit improvement ratio (DAST vs comparators)."""
    plot_stz_trend(
        stats_df,
        dataset_target=dataset_target,
        sweep=sweep,
        n_sims=n_sims,
        out_stem=out_stem,
        fig_dir=fig_dir,
        eval_method="net_profit",
        ylabel="DAS net-profit improvement ratio",
        title_suffix="net profit (factual Y − cost)",
    )


def plot_trend(
    stats_df: pd.DataFrame,
    *,
    dataset_target: str,
    sweep: SweepConfig,
    n_sims: int,
    out_stem: str,
    fig_dir: Path,
    eval_method: str = "dr",
) -> None:
    labels = ordered_labels(stats_df["Baseline_Label"].unique().tolist())
    x_vals = sorted(stats_df["x_value"].unique())
    x_n = [sweep.to_display_x(x) for x in x_vals]
    eval_label = eval_method_title(eval_method)

    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    for label in labels:
        sub = stats_df[stats_df["Baseline_Label"] == label].sort_values("x_value")
        if sub.empty:
            continue
        base = COMPARATOR_COLORS.get(label, "#333333AF")
        color = to_rgba(base)
        x = np.array([sweep.to_display_x(v) for v in sub["x_value"].values])
        y = sub["Mean"].values
        yerr = sub["CI"].values
        _plot_mean_with_ci_band(
            ax, x, y, yerr, color=color, label=label
        )

    ax.axhline(
        0.0,
        color="#C1121F",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        zorder=1,
    )

    ax.set_xlabel(sweep.x_label, fontweight="bold", labelpad=8)
    ax.set_ylabel("DAS improvement ratio (%)", fontweight="bold", labelpad=8)
    ax.set_title(
        _title_with_eval_suffix(
            f"DAS improvement ratio on {dataset_target}", eval_label
        ),
        fontweight="bold",
        fontsize=13,
        pad=20,
    )
    ax.text(
        0.5,
        1.01,
        sweep.subtitle(n_sims),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
    )

    ax.set_xticks(x_n)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_x_tick_formatter(sweep)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    ax.set_axisbelow(True)
    ax.grid(True, axis="both", linestyle=":", linewidth=0.5, alpha=0.55)
    sns.despine(ax=ax, top=True, right=True)

    _set_improvement_ylim(ax)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=3,
        frameon=True,
        framealpha=0.92,
        edgecolor="#D0D0D0",
        fancybox=False,
        fontsize=7,
        title="Comparator",
        title_fontsize=8,
        borderpad=0.25,
        labelspacing=0.25,
        columnspacing=0.55,
        handletextpad=0.25,
        handlelength=0.9,
        markerscale=0.8,
    )

    _save_plot_csv(stats_df, fig_dir, out_stem, sweep, dataset_target, n_sims, eval_method)
    _save_fig(fig, fig_dir, out_stem)


def plot_stz_trend(
    stats_df: pd.DataFrame,
    *,
    dataset_target: str,
    sweep: SweepConfig,
    n_sims: int,
    out_stem: str,
    fig_dir: Path,
    eval_method: str = "stz_vr",
    ylabel: str | None = None,
    title_suffix: str | None = None,
) -> None:
    """Plot DAS_advantage_ratio (STZ / STZ-VR) or net-profit improvement trend."""
    labels = ordered_labels(stats_df["Baseline_Label"].unique().tolist())
    x_vals = sorted(stats_df["x_value"].unique())
    x_n = [sweep.to_display_x(x) for x in x_vals]
    if ylabel is None:
        ylabel = "DAS improvement ratio (%)"
    if title_suffix is None:
        title_suffix = eval_method_title(eval_method)

    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    for label in labels:
        sub = stats_df[stats_df["Baseline_Label"] == label].sort_values("x_value")
        if sub.empty:
            continue
        base = COMPARATOR_COLORS.get(label, "#333333AF")
        color = to_rgba(base)
        x = np.array([sweep.to_display_x(v) for v in sub["x_value"].values])
        y = sub["Mean"].values
        yerr = sub["CI"].values
        _plot_mean_with_ci_band(
            ax, x, y, yerr, color=color, label=label
        )

    ax.axhline(
        0.0,
        color="#C1121F",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        zorder=1,
    )

    ax.set_xlabel(sweep.x_label, fontweight="bold", labelpad=8)
    ax.set_ylabel(ylabel, fontweight="bold", labelpad=8)
    ax.set_title(
        _title_with_eval_suffix(
            f"DAS improvement on {dataset_target}", title_suffix
        ),
        fontweight="bold",
        fontsize=13,
        pad=20,
    )
    ax.text(
        0.5,
        1.01,
        sweep.subtitle(n_sims),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
    )

    ax.set_xticks(x_n)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_x_tick_formatter(sweep)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    ax.set_axisbelow(True)
    ax.grid(True, axis="both", linestyle=":", linewidth=0.5, alpha=0.55)
    sns.despine(ax=ax, top=True, right=True)

    _set_improvement_ylim(ax)
    ax.legend(
        loc="upper right",
        # Gap under Policy Tree / above the mid cluster (after top pad).
        bbox_to_anchor=(0.98, 0.97),
        ncol=3,
        frameon=True,
        framealpha=0.92,
        edgecolor="#D0D0D0",
        fancybox=False,
        fontsize=7,
        title="Comparator",
        title_fontsize=8,
        borderpad=0.25,
        labelspacing=0.25,
        columnspacing=0.55,
        handletextpad=0.25,
        handlelength=0.9,
        markerscale=0.8,
    )

    _save_plot_csv(stats_df, fig_dir, out_stem, sweep, dataset_target, n_sims, eval_method)
    _save_fig(fig, fig_dir, out_stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot DAS improvement ratio vs. pilot fraction or sample fraction "
            "(inferred from exp-dir / pickle names)."
        )
    )
    parser.add_argument(
        "exp_dir",
        nargs="?",
        default=None,
        help="Directory with experiment pickle files.",
    )
    parser.add_argument(
        "--exp-dir",
        "--exp_dir",
        dest="exp_dir_opt",
        default=None,
        help="Same as positional exp_dir.",
    )
    parser.add_argument(
        "--fig-dir",
        "--fig_dir",
        default=None,
        help="Output directory for figures (default: same as --exp-dir).",
    )
    parser.add_argument(
        "--min-sims",
        "--min_sims",
        type=int,
        default=1,
        help="Minimum completed simulations required per pickle.",
    )
    parser.add_argument(
        "--metric",
        default=None,
        choices=[
            "improvement",
            "advantage",
            "both",
            "net_profit",
            "treatment_rate",
        ],
        help=(
            "improvement: OPE lift (dr, dm). "
            "advantage: STZ / STZ-VR (needs *_stz.pkl). "
            "both: improvement + advantage (default for sample/pilot sweeps). "
            "net_profit / treatment_rate: cost-aware metrics (needs *_stz.pkl). "
            "Omitted on treatment_cost sweeps: figures go to gross/ and net/ only."
        ),
    )
    parser.add_argument(
        "--min-sweep-value",
        "--min_sweep_value",
        "--min-pilot-frac",
        "--min_pilot_frac",
        type=float,
        default=None,
        metavar="X",
        help=(
            "Only plot sweep points with x_value >= X "
            "(pilot_frac or sample_frac). Default: plot all available points."
        ),
    )
    parser.add_argument(
        "--outlier-filter",
        action="store_true",
        help=(
            "Enable statistical outlier filtering for improvement and STZ plots "
            "(per sweep point, comparator)."
        ),
    )
    parser.add_argument(
        "--outlier-method",
        choices=["nstd", "iqr"],
        default=_DEFAULT_OUTLIER_METHOD,
        help=(
            "Outlier rule within each (sweep point, comparator) group: "
            "nstd (mean±k·std, MAD if σ=0) or iqr (Tukey Q1/Q3±k·IQR)."
        ),
    )
    parser.add_argument(
        "--remove-extreme", nargs="?", const=1, default=0, type=int, metavar="N",
        help="Drop N paired lifts from each tail per comparator, point and evaluation method (default with flag: 1).",
    )
    parser.add_argument(
        "--outlier-n-std",
        type=float,
        default=_DEFAULT_OUTLIER_N_STD,
        help=(
            "For --outlier-method nstd: drop records with |z| above this "
            "many sample std devs (default: 3)."
        ),
    )
    parser.add_argument(
        "--outlier-iqr-k",
        type=float,
        default=_DEFAULT_OUTLIER_IQR_K,
        help=(
            "For --outlier-method iqr: Tukey fence multiplier (default: 1.5)."
        ),
    )
    args = parser.parse_args()
    if args.remove_extreme < 0:
        parser.error("--remove-extreme requires a nonnegative integer")
    return args


def plot_evaluation_panels(
    summaries: dict[str, pd.DataFrame],
    *,
    sweep: SweepConfig,
    plot_title: str,
    fig_dir: Path,
    out_stem: str,
    net: bool = False,
    panels: tuple[tuple[str, str], ...] = EVAL_PANELS,
    two_by_two: bool = False,
    large_legend: bool = False,
) -> None:
    """Draw the evaluation methods for a sweep on one page."""
    if not summaries:
        return

    sweep_values = sorted({value for frame in summaries.values() for value in frame["x_value"]})
    ticks = [sweep.to_display_x(value) for value in sweep_values]
    legend_handles = {}
    if two_by_two:
        fig, grid = plt.subplots(2, 2, figsize=(12.8, 12), sharex=True, squeeze=False)
        axes = list(grid.flat)
    else:
        n_rows = (len(panels) + 2) // 3
        fig, grid = plt.subplots(n_rows, 3, figsize=(14, 7.5 if n_rows == 1 else 4 * n_rows),
                                 sharex=True, squeeze=False)
        axes = list(grid.flat)[:len(panels)]
        for ax in list(grid.flat)[len(panels):]:
            ax.set_visible(False)

    for ax, letter, (method, title) in zip(axes, "abcdef", panels):
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=20)
        key = f"{method}_net" if net and method in DEFAULT_EVAL_METHODS else method
        frame = summaries.get(key)
        if frame is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        else:
            for label, rows in frame.groupby("Baseline_Label"):
                rows = rows.sort_values("x_value")
                _plot_mean_with_ci_band(
                    ax,
                    rows["x_value"].map(sweep.to_display_x).to_numpy(),
                    rows["Mean"],
                    rows["CI"],
                    color=to_rgba(COMPARATOR_COLORS.get(label, "#333333AF")),
                    label=label,
                )
                legend_handles[label] = ax.lines[-1]

        ax.axhline(0, color="#C1121F", linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_x_tick_formatter(sweep)))
        ax.tick_params(axis="both", labelsize=15)
        if len(ticks) > 8:
            ax.tick_params(axis="x", labelrotation=45)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
        sns.despine(ax=ax)

    labels = ordered_labels(list(legend_handles))
    fig.suptitle(plot_title, fontsize=24, fontweight="bold")
    fig.supylabel(NET_GAP_LABEL if net else "DAS improvement ratio (%)", fontsize=19, fontweight="bold",
                  x=0.035 if large_legend else 0.012)
    legend_cols = max(1, (len(labels) + 2) // 3) if large_legend else 5
    legend = fig.legend(
        [legend_handles[label] for label in labels],
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=legend_cols,
        frameon=False,
        title="Comparator",
        fontsize=15 if large_legend else None,
        title_fontsize=16 if large_legend else None,
    )
    if two_by_two or len(panels) == 3:
        # Keep a fixed gap above the legend even when its row count changes.
        legend_top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
        xlabel_y = legend_top + 10 / (72 * fig.get_figheight())
    else:
        xlabel_y = 0.100 + 0.032 * (max(0, len(labels) - 1) // legend_cols)
    fig.supxlabel(sweep.x_label, fontsize=19, fontweight="bold", y=xlabel_y)
    top = 0.94 if large_legend else 1
    _save_fig(fig, fig_dir, out_stem, layout_rect=(0.025, xlabel_y + 0.01, 1, top))


def remove_single_evaluation_figures(panel_pdf: Path) -> None:
    """Remove the legacy single panels after the combined PDF is published."""
    prefix = panel_pdf.stem.removesuffix("_panels")
    if panel_pdf.parent.name in ("gross", "net"):
        prefix = prefix.removesuffix(f"_{panel_pdf.parent.name}")
    for method, _ in EVAL_PANELS:
        panel_pdf.with_name(f"{prefix}_{method}.pdf").unlink(missing_ok=True)
    panel_pdf.with_name(f"{prefix}_ipw.pdf").unlink(missing_ok=True)
    panel_pdf.with_name(f"{prefix}_dual_dr.pdf").unlink(missing_ok=True)


def _run_improvement_plots(
    experiments: list[dict],
    baselines: list[str],
    *,
    sweep: SweepConfig,
    plot_title: str,
    slug: str,
    n_sims: int,
    fig_dir: Path,
    das_algo: str = DAST_ALGO,
    filter_outliers: bool,
    outlier_method: str,
    trim_per_tail: int = 1,
    n_std: float,
    iqr_k: float,
    eval_methods: list[str] | None = None,
    file_eval_names: dict[str, str] | None = None,
    offline_net: bool = False,
    separate_figures: bool = True,
    min_sims: int = 1,
) -> dict[str, pd.DataFrame]:
    summaries = {}
    methods = eval_methods or DEFAULT_EVAL_METHODS
    for ev in methods:
        if offline_net:
            stats_df, n_kept, n_filtered = summarize_net_ope_by_sweep(
                experiments,
                baselines,
                ev,
                das_algo=das_algo,
                filter_outliers=filter_outliers,
                outlier_method=outlier_method,
                trim_per_tail=trim_per_tail,
                n_std=n_std,
                iqr_k=iqr_k,
            )
        else:
            stats_df, n_kept, n_filtered = summarize_by_sweep(
                experiments,
                baselines,
                ev,
                das_algo=das_algo,
                min_sims=min_sims,
                filter_outliers=filter_outliers,
                outlier_method=outlier_method,
                trim_per_tail=trim_per_tail,
                n_std=n_std,
                iqr_k=iqr_k,
            )
        if filter_outliers and n_filtered:
            print(
                f"[INFO] OPE eval={ev}: kept {n_kept} lift records, "
                f"filtered {n_filtered} outlier(s)"
            )
        if stats_df.empty:
            print(f"[WARN] No data for eval_method={ev}; skip OPE plot.")
            continue
        file_ev = (file_eval_names or {}).get(ev, ev)
        out_stem = f"{sweep.out_stem_prefix}_{slug}_{file_ev}"
        if separate_figures:
            plot_trend(
                stats_df,
                dataset_target=plot_title,
                sweep=sweep,
                n_sims=n_sims,
                out_stem=out_stem,
                fig_dir=fig_dir,
                eval_method=ev,
            )
        else:
            metric = file_ev + NET_GAP_SUFFIX if offline_net else ev
            _save_plot_csv(stats_df, fig_dir, out_stem, sweep, plot_title, n_sims,
                           metric, net_gap=offline_net)
        summaries[ev] = stats_df
    return summaries


def _run_advantage_plots(
    experiments: list[dict],
    baselines: list[str],
    *,
    sweep: SweepConfig,
    plot_title: str,
    slug: str,
    n_sims: int,
    fig_dir: Path,
    das_algo: str = DAST_ALGO,
    filter_outliers: bool,
    outlier_method: str,
    trim_per_tail: int = 1,
    n_std: float,
    iqr_k: float,
    stz_variants=STZ_VARIANTS,
    net_stz: bool = False,
    separate_figures: bool = True,
    min_sims: int = 1,
) -> dict[str, pd.DataFrame]:
    summaries = {}
    for stz_key, stz_fn in stz_variants:
        stz_df, n_kept, n_filtered = summarize_stz_by_sweep(
            experiments,
            baselines,
            stz_fn=stz_fn,
            min_sims=min_sims,
            net_stz=net_stz,
            das_algo=das_algo,
            filter_outliers=filter_outliers,
            outlier_method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
        if filter_outliers and n_filtered:
            print(
                f"[INFO] {stz_key}: kept {n_kept} advantage records, "
                f"filtered {n_filtered} outlier(s)"
            )
        if stz_df.empty:
            print(f"[WARN] {stz_key} returned no finite values; skip plot.")
            continue
        out_stem = f"{sweep.out_stem_prefix}_{slug}_{stz_key}"
        if separate_figures:
            plot_stz_trend(
                stz_df,
                dataset_target=plot_title,
                sweep=sweep,
                n_sims=n_sims,
                out_stem=out_stem,
                fig_dir=fig_dir,
                eval_method=stz_key,
            )
        else:
            metric = stz_key + NET_GAP_SUFFIX if net_stz else stz_key
            _save_plot_csv(stz_df, fig_dir, out_stem, sweep, plot_title, n_sims,
                           metric, net_gap=net_stz)
        summaries[stz_key] = stz_df
    return summaries


def is_uniform_cost_sweep(kind, params):
    algorithms = params["ALGO_LIST"]
    return (kind == "treatment_cost"
            and any(key.startswith("uniform") for key in algorithms)
            and all(key in DAS_ACTIONS or key == DAST_ALGO or key.startswith("uniform")
                    for key in algorithms))


def plot_cost_policy_values(experiments, fig_dir, trim_per_tail=0):
    """Compare absolute net values and DAS treatment rates on the same cost grid."""
    points = sorted(experiments, key=lambda exp: exp["params"]["treatment_cost"])
    params = points[0]["params"]
    if params["dataset"] == "hillstrom" and params["target_col"] == "conversion":
        points = [exp for exp in points if 0 <= exp["params"]["treatment_cost"] <= 0.010]
        if not points:
            raise ValueError("No Hillstrom conversion results in [0, 0.010].")
    algorithms = {key for exp in points for run in exp["results"] for key in run}
    das = [key for key in (*DAS_ACTIONS, DAST_ALGO) if key in algorithms]
    uniform = sorted(key for key in algorithms if key.startswith("uniform_"))
    costs = np.array([exp["params"]["treatment_cost"] for exp in points])
    if not das or not uniform:
        raise ValueError("Cost comparison requires DAS and uniform results.")

    methods = dict(METHOD_SPECS)
    series = {}
    for method, label in methods.items():
        series[method] = _cost_policy_means(points, costs, das + uniform, method, trim_per_tail)
    # Each method contributes one mean per policy and cost, after any per-method trimming.
    series["mean"] = np.mean(list(series.values()), axis=0)
    for method, data in series.items():
        label = methods.get(method, "Mean")
        filename = f"treatment_cost_{label.lower().replace('-', '_').replace(' ', '_')}.pdf"
        _plot_cost_method(points, costs, das, uniform, data, label, fig_dir / filename)


def _cost_policy_means(points, costs, algorithms, method, trim_per_tail):
    series = []
    for algo in algorithms:
        means = []
        for exp, cost in zip(points, costs):
            values, rates = [], []
            for run in exp["results"]:
                if algo not in run:
                    continue
                rate = treatment_rate(run, algo)
                if not np.isfinite(rate):
                    continue
                rates.append(rate)
                if method == "stz_vr":
                    value = matched_action_value(run, algo, variance_reduced=True) - cost * rate
                else:
                    value = compute_net_ope_value(run, algo, f"{method}_net", cost)
                if np.isfinite(value):
                    values.append(value)
            if not values:
                raise ValueError(f"Missing {method} values or treatment assignments for {algo} at {cost}")
            if trim_per_tail and len(values) > 2 * trim_per_tail:
                values = sorted(values)[trim_per_tail:-trim_per_tail]
            if trim_per_tail and len(rates) > 2 * trim_per_tail:
                rates = sorted(rates)[trim_per_tail:-trim_per_tail]
            means.append((np.mean(values), np.mean(rates)))
        series.append(means)
    return np.asarray(series)


def _plot_cost_method(points, costs, das, uniform, data, label, output):
    params = points[0]["params"]
    fig, (value_ax, rate_ax) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                           gridspec_kw={"height_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.12, right=.97, top=.80, bottom=.105, hspace=.29)
    # Nested markers keep coincident estimates visible at the same cost.
    das_styles = {
        "dast-logistic-action": ("#005AC8", "o", 10),
        "dast-dim-action": ("#D62645", "s", 6),
        "dast-dr-action": ("#008355", "^", 4),
        DAST_ALGO: ("#005AC8", "D", 7),
    }
    for i, (algo, means) in enumerate(zip(das + uniform, data)):
        value, rate = means.T
        if algo in das:
            color, marker, size = das_styles[algo]
            style = dict(color=color, marker=marker, markersize=size, linewidth=2.2,
                         markerfacecolor=color if marker == "^" else "white", markeredgewidth=1.5)
            rate_ax.plot(costs, rate * 100, **style)
        else:
            j = i - len(das)
            style = dict(color=("#202124", "#D47B00", "#893CBA")[j],
                         linestyle=("--", ":", "-.")[j], linewidth=2.3, zorder=1)
        value_ax.plot(costs, value, label=baseline_label(algo), **style)

    dataset, outcome = format_plot_title(params).split(" – ", 1)
    fig.suptitle(f"Treatment cost and policy performance on {dataset} {outcome.lower()}",
                 fontsize=19, fontweight="bold", y=.98)
    fig.text(.5, .925, f"μ = {params['mu_model_type']}     ·     N = {points[0]['n_cohort']:,}",
             ha="center", fontsize=13)
    handles, labels = value_ax.get_legend_handles_labels()
    order = range(len(handles))
    if len(das) == len(uniform):
        order = [idx for i in range(len(das)) for idx in (i, i + len(das))]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, .918),
               frameon=False, fontsize=13, handlelength=3.4)
    heading = ("A   Mean net policy value across AIPW, Matched-Action and Direct Method"
               if label == "Mean" else f"A   Estimated net policy value ({label})")
    value_ax.set_title(heading, loc="left", fontweight="bold")
    value_ax.set_ylabel("Net value per user")
    value_ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    # Keep the zero reference only when the plotted net values span zero.
    values = data[:, :, 0]
    if values.min() <= 0 <= values.max():
        value_ax.axhline(0, color="#89939F", lw=.9, zorder=0)
    value_ax.margins(y=.05)
    rate_ax.set_title("B   Treatment rate", loc="left", fontweight="bold")
    rate_ax.set_ylabel("Users treated (%)")
    rate_ax.set_ylim(-4, 104)
    if params["dataset"] == "hillstrom" and params["target_col"] == "conversion":
        rate_ax.set_xlim(0, 0.010)
        rate_ax.set_xticks(np.linspace(0, 0.010, 11))
        rate_ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        for ax in (value_ax, rate_ax):
            for line in ax.lines:
                line.set_clip_on(False)
    elif params["dataset"] == "criteo" and len(costs) > 1:
        # Keep the actual cost spacing without crowding labels near the crossover.
        rate_ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        rate_ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        rate_ax.set_xticks(costs, minor=True)
    else:
        rate_ax.set_xticks(costs)
        rate_ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    rate_ax.set_xlabel("Treatment cost relative to the value of one response", labelpad=9)
    for ax in (value_ax, rate_ax):
        ax.grid(False)
        ax.grid(axis="y", color="#DFE4E9", linewidth=.7)
        ax.margins(x=.025)
        ax.tick_params(labelsize=11)
        sns.despine(ax=ax)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _run_treatment_cost_plots(
    experiments: list[dict],
    baselines: list[str],
    *,
    sweep: SweepConfig,
    plot_title: str,
    slug: str,
    n_sims: int,
    fig_dir: Path,
    das_algo: str = DAST_ALGO,
    filter_outliers: bool,
    outlier_method: str,
    trim_per_tail: int = 1,
    n_std: float,
    iqr_k: float,
    panels=EVAL_PANELS,
) -> None:
    """Plot all cost points into gross/ and net/ (evaluation-type subdirs only)."""
    gross_dir = fig_dir / "gross"
    net_dir = fig_dir / "net"
    methods = {method for method, _ in panels}

    # Remove legacy root-level trend figures from older plot_trend versions.
    for pattern in ("trend_treatment_cost_*.png", "trend_treatment_cost_*.pdf"):
        for old in fig_dir.glob(pattern):
            old.unlink()
            print(f"[INFO] Removed legacy figure: {old.name}")

    print("=== gross/ (all treatment_cost points) ===")
    gross_ope = _run_improvement_plots(
        experiments,
        baselines,
        sweep=sweep,
        plot_title=plot_title,
        slug=slug,
        n_sims=n_sims,
        fig_dir=gross_dir,
        das_algo=das_algo,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
        eval_methods=[method for method in DEFAULT_EVAL_METHODS if method in methods],
        separate_figures=False,
    )
    gross_stz = _run_advantage_plots(
        experiments,
        baselines,
        sweep=sweep,
        plot_title=plot_title,
        slug=slug,
        n_sims=n_sims,
        fig_dir=gross_dir,
        das_algo=das_algo,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
        separate_figures=False,
        stz_variants=tuple((key, fn) for key, fn in STZ_VARIANTS if key in methods),
    )
    panel_stem = f"treatment_cost_{slug}_gross_panels"
    plot_evaluation_panels(
        gross_ope | gross_stz,
        sweep=sweep,
        plot_title=f"{plot_title} (gross)",
        fig_dir=gross_dir,
        out_stem=panel_stem,
        panels=panels,
    )
    if gross_ope or gross_stz:
        remove_single_evaluation_figures(gross_dir / f"{panel_stem}.pdf")

    print("=== net/ (all treatment_cost points) ===")
    net_ope = _run_improvement_plots(
        experiments,
        baselines,
        sweep=sweep,
        plot_title=plot_title,
        slug=slug,
        n_sims=n_sims,
        fig_dir=net_dir,
        das_algo=das_algo,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
        eval_methods=[method for method in OPE_NET_EVAL_METHODS if OPE_NET_FILE_NAMES[method] in methods],
        file_eval_names=OPE_NET_FILE_NAMES,
        offline_net=True,
        separate_figures=False,
    )
    net_stz = _run_advantage_plots(
        experiments,
        baselines,
        sweep=sweep,
        plot_title=plot_title,
        slug=slug,
        n_sims=n_sims,
        fig_dir=net_dir,
        das_algo=das_algo,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
        stz_variants=tuple((key, fn) for key, fn in STZ_NET_VARIANTS if key in methods),
        net_stz=True,
        separate_figures=False,
    )
    panel_stem = f"treatment_cost_{slug}_net_panels"
    plot_evaluation_panels(
        net_ope | net_stz,
        sweep=sweep,
        plot_title=f"{plot_title} (net)",
        fig_dir=net_dir,
        out_stem=panel_stem,
        net=True,
        panels=panels,
    )
    if net_ope or net_stz:
        remove_single_evaluation_figures(net_dir / f"{panel_stem}.pdf")


def _run_net_profit_plots(
    experiments: list[dict],
    baselines: list[str],
    *,
    sweep: SweepConfig,
    plot_title: str,
    slug: str,
    n_sims: int,
    fig_dir: Path,
    das_algo: str = DAST_ALGO,
    filter_outliers: bool,
    outlier_method: str,
    trim_per_tail: int = 1,
    n_std: float,
    iqr_k: float,
) -> None:
    stats_df, n_kept, n_filtered = summarize_net_profit_by_sweep(
        experiments,
        baselines,
        das_algo=das_algo,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
    )
    if filter_outliers and n_filtered:
        print(
            f"[INFO] net_profit: kept {n_kept} records, "
            f"filtered {n_filtered} outlier(s)"
        )
    if stats_df.empty:
        print("[WARN] No net-profit data; skip net profit plot.")
        return
    out_stem = f"{sweep.out_stem_prefix}_{slug}_net_profit"
    plot_net_profit_trend(
        stats_df,
        dataset_target=plot_title,
        sweep=sweep,
        n_sims=n_sims,
        out_stem=out_stem,
        fig_dir=fig_dir,
    )


def _run_treatment_rate_plots(
    experiments: list[dict],
    baselines: list[str],
    *,
    sweep: SweepConfig,
    plot_title: str,
    slug: str,
    n_sims: int,
    fig_dir: Path,
    das_algo: str = DAST_ALGO,
    filter_outliers: bool,
    outlier_method: str,
    trim_per_tail: int = 1,
    n_std: float,
    iqr_k: float,
) -> None:
    algos = [das_algo] + baselines
    stats_df, n_kept, n_filtered = summarize_treatment_rate_by_sweep(
        experiments,
        algos,
        filter_outliers=filter_outliers,
        outlier_method=outlier_method,
        trim_per_tail=trim_per_tail,
        n_std=n_std,
        iqr_k=iqr_k,
    )
    if filter_outliers and n_filtered:
        print(
            f"[INFO] treatment_rate: kept {n_kept} records, "
            f"filtered {n_filtered} outlier(s)"
        )
    if stats_df.empty:
        print("[WARN] No treatment-rate data; skip treatment rate plot.")
        return
    out_stem = f"{sweep.out_stem_prefix}_{slug}_treatment_rate"
    plot_treatment_rate_trend(
        stats_df,
        dataset_target=plot_title,
        sweep=sweep,
        n_sims=n_sims,
        out_stem=out_stem,
        fig_dir=fig_dir,
    )


def _ensure_implementation_data(experiments: list[dict], *, load_pkl=_pkl_load) -> int:
    n_merged = merge_stz_sidecars(experiments, load_pkl=load_pkl)
    if n_merged:
        print(f"Merged implementation data from STZ sidecars: {n_merged} runs")
    return sum(
        1
        for exp in experiments
        for run in exp["results"]
        if run.get("implementation") is not None
    )


def main() -> None:
    args = parse_args()
    exp_dir_arg = args.exp_dir_opt or args.exp_dir
    if not exp_dir_arg:
        raise SystemExit("error: exp_dir required (positional or --exp-dir)")
    warnings.simplefilter(action="ignore", category=FutureWarning)
    configure_plot_style()

    exp_dir = Path(exp_dir_arg).expanduser().resolve()
    fig_dir = (
        Path(args.fig_dir).expanduser().resolve()
        if args.fig_dir is not None
        else exp_dir
    )
    sweep_kind = detect_sweep_kind(exp_dir)
    metric = args.metric
    if metric is None:
        metric = "treatment_cost" if sweep_kind == "treatment_cost" else "both"
    experiments, incomplete_pkls = load_experiment_pkls(
        exp_dir, min_sims=args.min_sims, sweep_kind=sweep_kind
    )
    min_x = resolve_min_sweep_value(args)
    if min_x is not None:
        experiments = filter_experiments_by_min_x(
            experiments,
            min_x,
            sweep_kind=sweep_kind,
        )

    params0, sweep = assert_consistent_experiment_meta(experiments, sweep_kind)

    if metric != "improvement" or params0.get("target_col") in RATE_LABELS:
        n_impl = _ensure_implementation_data(experiments)
    else:
        n_impl = 0
    if metric == "treatment_cost" and is_uniform_cost_sweep(sweep_kind, params0):
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_cost_policy_values(experiments, fig_dir, args.remove_extreme)
        return
    if metric in ("improvement", "advantage", "both", "treatment_cost"):
        plot_outcome_rate_ranks(experiments, fig_dir, sweep_kind, trim_per_tail=args.remove_extreme)
    print_incomplete_pkl_warning(incomplete_pkls, experiments, args.min_sims)
    for ref, baselines, title in das_comparisons(experiments):
        _plot_comparison(args, experiments, sweep, metric, exp_dir, fig_dir, title, ref, baselines, n_impl)


def _plot_comparison(args, experiments, sweep, metric, exp_dir, fig_dir, plot_title,
                     das_algo, baselines, n_runs_with_impl):
    params0 = experiments[0]["params"]
    n_sims = int(params0.get("N_sim", 100))

    print(f"Loaded {len(experiments)} experiments from {exp_dir}")
    print(f"Figures -> {fig_dir}")
    print(f"Sweep axis: {sweep.kind}")
    print(
        f"{sweep.x_label}: "
        f"{[sweep.to_display_x(e['x_value']) for e in experiments]} "
        f"(stored {[sweep.kind]}={[e['x_value'] for e in experiments]})"
    )
    if sweep.fixed_pilot_frac is not None:
        print(f"Fixed pilot fraction: {sweep.format_fixed_pilot_frac()}")
    print(f"Comparators: {baselines}")
    print(f"Dataset: {params0.get('dataset')}")
    print(f"Target metric (target_col): {params0.get('target_col')}")
    print(f"Plot title: {plot_title}")
    print(f"Metric: {metric}")

    slug = comparison_slug(params0, das_algo)
    trim_per_tail = args.remove_extreme
    filter_outliers = args.outlier_filter or trim_per_tail > 0
    outlier_method = "trim" if args.remove_extreme else args.outlier_method
    n_std = float(args.outlier_n_std)
    iqr_k = float(args.outlier_iqr_k)
    if filter_outliers:
        if outlier_method == "trim":
            print(f"Outlier filter: {describe_tail_trim(trim_per_tail)}")
        elif outlier_method == "iqr":
            print(
                "Outlier filter: "
                f"IQR {iqr_k:g}× per (sweep point, comparator); "
                "skip if IQR=0 or n<4"
            )
        else:
            print(
                "Outlier filter: "
                f"{n_std:g}σ per (sweep point, comparator); MAD if σ=0"
            )

    if metric == "treatment_cost":
        if n_runs_with_impl == 0:
            print(
                "[WARN] No run has 'implementation' data; STZ plots will be skipped. "
                "Re-run with save_offline_data=True."
            )
        _run_treatment_cost_plots(
            experiments,
            baselines,
            sweep=sweep,
            plot_title=plot_title,
            slug=slug,
            n_sims=n_sims,
            fig_dir=fig_dir,
            das_algo=das_algo,
            filter_outliers=filter_outliers,
            outlier_method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )
        return

    do_improvement = metric in ("improvement", "both")
    do_advantage = metric in ("advantage", "both")
    do_net_profit = metric == "net_profit"
    do_treatment_rate = metric == "treatment_rate"

    # ---- OPE improvement ----
    if do_improvement:
        _run_improvement_plots(
            experiments,
            baselines,
            sweep=sweep,
            plot_title=plot_title,
            slug=slug,
            n_sims=n_sims,
            fig_dir=fig_dir,
            das_algo=das_algo,
            filter_outliers=filter_outliers,
            outlier_method=outlier_method,
            trim_per_tail=trim_per_tail,
            n_std=n_std,
            iqr_k=iqr_k,
        )

    needs_impl = do_advantage or do_net_profit or do_treatment_rate
    if needs_impl:
        if n_runs_with_impl == 0:
            print(
                "[WARN] No run has 'implementation' data. "
                "Re-run with save_offline_data=True; STZ data lives in *_stz.pkl "
                "(local sidecar, merged automatically when present)."
            )
        else:
            if do_net_profit or do_treatment_rate:
                impl_x = sorted({e["x_value"] for e in experiments})
                print(
                    f"Impl sweep points ({sweep.x_label}): "
                    f"{[sweep.to_display_x(x) for x in impl_x]}"
                )
                print(f"Runs with implementation data: {n_runs_with_impl}")

            if do_net_profit:
                _run_net_profit_plots(
                    experiments,
                    baselines,
                    sweep=sweep,
                    plot_title=plot_title,
                    slug=slug,
                    n_sims=n_sims,
                    fig_dir=fig_dir,
                    das_algo=das_algo,
                    filter_outliers=filter_outliers,
                    outlier_method=outlier_method,
                    trim_per_tail=trim_per_tail,
                    n_std=n_std,
                    iqr_k=iqr_k,
                )

            if do_treatment_rate:
                _run_treatment_rate_plots(
                    experiments,
                    baselines,
                    sweep=sweep,
                    plot_title=plot_title,
                    slug=slug,
                    n_sims=n_sims,
                    fig_dir=fig_dir,
                    das_algo=das_algo,
                    filter_outliers=filter_outliers,
                    outlier_method=outlier_method,
                    trim_per_tail=trim_per_tail,
                    n_std=n_std,
                    iqr_k=iqr_k,
                )

    # ---- DAS advantage ratio (STZ / STZ-VR) ----
    if do_advantage:
        if n_runs_with_impl == 0:
            print("[WARN] STZ advantage skipped: no implementation data.")
        else:
            stz_x = sorted({e["x_value"] for e in experiments})
            print(
                f"STZ sweep points ({sweep.x_label}): "
                f"{[sweep.to_display_x(x) for x in stz_x]}"
            )
            print(f"Runs with implementation data: {n_runs_with_impl}")
            _run_advantage_plots(
                experiments,
                baselines,
                sweep=sweep,
                plot_title=plot_title,
                slug=slug,
                n_sims=n_sims,
                fig_dir=fig_dir,
                das_algo=das_algo,
                filter_outliers=filter_outliers,
                outlier_method=outlier_method,
                trim_per_tail=trim_per_tail,
                n_std=n_std,
                iqr_k=iqr_k,
            )

if __name__ == "__main__":
    main()
