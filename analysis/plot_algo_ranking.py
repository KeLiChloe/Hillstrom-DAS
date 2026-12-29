"""
Algorithm ranking heatmaps for sample_frac sweeps.

At each sample_frac point and evaluation method:
  1. score each algorithm by its mean metric over runs
  2. rank algorithms (1 = best)

Two figures:
  (A) mean_rank_sample_frac — average ranks over sample sizes; x = eval methods
  (B) mean_rank_by_sample_size — average ranks over eval methods; x = sample size

Saves a PDF for each heatmap and a shared rank_data.csv. Conversion and visit
sweeps also get a table with the absolute rate and rank in each cell.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ANALYSIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ANALYSIS_DIR.parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cohort_split import cohort_size, comparable_sample_splits, sample_sweep_fraction
from plot_style import baseline_color, baseline_label, to_rgba  # noqa: E402
from stz import matched_action_value  # noqa: E402

DAST_KEY = "dast"
DAST_LABEL = "DAS"
DAST_COLOR = "#000000"
SKIP_KEYS = {"seed", "implementation", "random"}

METHOD_SPECS = (
    ("dm", "Direct Method"),
    ("ipw", "IPW"),
    ("stz", "Matched-Action"),
)

EXP_DEC_METHOD_SPECS = (
    ("ipw", "IPW"),
    ("dr", "AIPW"),
    ("stz", "Matched Action"),
    ("dm", "DM"),
)

_DATASET_BASE_N = {
    "hillstrom": 64_000,
    "criteo": 1_397_960,
    "lazada": cohort_size("lazada", 1.0),
}
RATE_METHODS = {"ipw": "IPW", "aipw": "AIPW", "stz": "STZ", "stz_vr": "STZ-VR"}
RATE_LABELS = {"conversion": "conversion", "visit": "visit rate", "response": "response rate"}


def _pkl_load(path: Path):
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, gzip.BadGzipFile):
        with open(path, "rb") as f:
            return pickle.load(f)


def _merge_stz_sidecar(data: dict, main_pkl: Path) -> None:
    stz_path = main_pkl.with_name(main_pkl.stem + "_stz" + main_pkl.suffix)
    if not stz_path.is_file():
        return
    stz = _pkl_load(stz_path)
    if stz.get("params", {}).get("data_split") != data["params"].get("data_split"):
        raise ValueError(f"{stz_path}: data partition differs from the main checkpoint")
    by_seed = {
        run["seed"]: run["implementation"]
        for run in stz.get("results", [])
        if isinstance(run, dict) and "implementation" in run
    }
    for run in data.get("results", []):
        seed = run.get("seed")
        if seed in by_seed and "implementation" not in run:
            run["implementation"] = by_seed[seed]


def _is_main_sample_frac_pkl(path: Path) -> bool:
    name = path.name
    return name.startswith("sample_frac_") and "_stz" not in name and name.endswith(".pkl")


def load_sample_frac_experiments(exp_dir: Path) -> list[dict]:
    experiments: list[dict] = []
    for path in sorted(exp_dir.glob("sample_frac_*.pkl")):
        if not _is_main_sample_frac_pkl(path):
            continue
        data = _pkl_load(path)
        _merge_stz_sidecar(data, path)
        results = data.get("results") or []
        if not results:
            continue
        experiments.append(
            {
                "path": path,
                "params": data.get("params", {}),
                "x_value": sample_sweep_fraction(data["params"]),
                "results": results,
            }
        )
    experiments.sort(key=lambda e: e["x_value"])
    return experiments


def discover_algorithms(results: list[dict]) -> list[str]:
    keys = set()
    for run in results:
        for k, v in run.items():
            if k in SKIP_KEYS or not isinstance(v, dict):
                continue
            keys.add(k)
    algos = sorted(keys)
    if DAST_KEY in algos:
        algos = [DAST_KEY] + [a for a in algos if a != DAST_KEY]
    return algos


def _check_partitions(experiments, sweep_kind):
    first = experiments[0]["params"].get("data_split")
    for e in experiments[1:]:
        split = e["params"].get("data_split")
        compatible = comparable_sample_splits(first, split) if sweep_kind == "sample_frac" else first == split
        if not compatible:
            raise ValueError("Cannot rank experiments from different data partitions.")


def _sample_size(exp):
    sizes = {r.get("implementation", {}).get("cohort_size") for r in exp["results"]}
    sizes.update([exp["params"].get("cohort_size"), exp.get("n_cohort")])
    sizes.discard(None)
    if len(sizes) > 1:
        raise ValueError("Inconsistent sample sizes in ranking data")
    return sizes.pop() if sizes else None


def plot_outcome_rate_ranks(
    experiments: list[dict], output_dir: Path, sweep_kind: str, *, experiment_title: str | None = None,
    trim_per_tail: int = 0, include_method_average: bool = False,
    use_available_seeds: bool = False, min_sims: int = 1,
    method_specs: tuple[tuple[str, str], ...] | None = None,
) -> None:
    """Plot each estimator's absolute outcome rate and rank on shared seeds."""
    _check_partitions(experiments, sweep_kind)
    target = experiments[0]["params"].get("target_col")
    if target not in RATE_LABELS:
        return
    if any(exp["params"].get("target_col") != target for exp in experiments):
        raise ValueError("Cannot rank outcome rates for different outcomes in one figure.")
    output = output_dir / f"estimated_{target}_rank.pdf"
    across_sizes = sweep_kind == "sample_frac"
    if method_specs is not None:
        methods = dict(method_specs)
    elif across_sizes:
        method_labels = dict(EXP_DEC_METHOD_SPECS)
        methods = {method: method_labels[method] for method in ("dr", "ipw", "stz", "dm")}
    else:
        methods = RATE_METHODS
    largest_conversion_only = across_sizes and target == "conversion"
    ranked_experiments = experiments
    if largest_conversion_only:
        def cohort_count(exp):
            n = _sample_size(exp)
            if n is not None:
                return n
            base_n = _DATASET_BASE_N.get(exp["params"].get("dataset"))
            return round(base_n * exp["x_value"]) if base_n is not None else None

        def size_key(exp):
            n = cohort_count(exp)
            return n if n is not None else exp["x_value"]

        largest = max(experiments, key=size_key)
        if not include_method_average:
            ranked_experiments = [largest]
    panels = {method: {} for method in methods}
    for experiment in ranked_experiments:
        runs = experiment["results"]
        point = float(experiment["x_value"])
        for method in methods:
            values_by_algo = {}
            for algo in discover_algorithms(runs):
                by_seed = {}
                for run in runs:
                    if method in ("stz", "stz_vr"):
                        value = matched_action_value(run, algo, variance_reduced=method == "stz_vr")
                    else:
                        key = "dr" if method == "aipw" else method
                        value = run.get(algo, {}).get(key, np.nan)
                    if np.isfinite(value):
                        by_seed[run["seed"]] = value
                if len(by_seed) >= min_sims:
                    values_by_algo[algo] = by_seed
            if not values_by_algo:
                continue
            if use_available_seeds:
                scores = {
                    algo: mean_rank_score(list(values.values()), trim_per_tail)
                    for algo, values in values_by_algo.items()
                }
            else:
                seeds = sorted(set.intersection(*(set(values) for values in values_by_algo.values())))
                if not seeds:
                    print(f"[WARN] No shared seeds for {method} at {sweep_kind}={experiment['x_value']}")
                    continue
                scores = {
                    algo: mean_rank_score([values[seed] for seed in seeds], trim_per_tail)
                    for algo, values in values_by_algo.items()
                }
            panels[method][point] = scores

    points = sorted({point for panel in panels.values() for point in panel})
    if not points:
        return
    if across_sizes:
        scores_by_size = panels
        by_method = {}
        for method, panel in panels.items():
            if not panel:
                by_method[method] = {}
                continue
            sets = [set(scores) for scores in panel.values()]
            valid_algorithms = sorted(set.union(*sets) if use_available_seeds else set.intersection(*sets))
            by_method[method] = {
                algo: np.mean([scores[algo] for scores in panel.values() if algo in scores])
                for algo in valid_algorithms
            }
        labels = list(methods.values())
        points = list(methods)
        panels = {"": by_method}
        xlabel = "Evaluation method"
    elif sweep_kind == "treatment_cost":
        labels = [f"{1000 * point:g}" for point in points]
        xlabel = r"Treatment cost ($\times 10^{-3}$)"
    else:
        labels = [f"{point:.0%}" for point in points]
        xlabel = "Pilot fraction"

    title = _rank_title(f"Estimated {RATE_LABELS[target]} (%) and rank", experiments, experiment_title,
                        show_target=False)
    if across_sizes:
        title += "\nEqual weight per sample size"
        if include_method_average and target == "conversion":
            shared_algorithms = sorted(set.intersection(*(set(scores) for scores in by_method.values())))
            averages = {
                algo: np.mean([scores[algo] for scores in by_method.values()])
                for algo in shared_algorithms
            }
            if averages:
                average_title = _rank_title("Mean estimated conversion", experiments, experiment_title,
                                            show_target=False)
                if method_specs is not None:
                    average_title += "\nEqual weights: " + ", ".join(methods.values())
                _plot_outcome_rank_grid(
                    {"": {"mean": averages}}, ["mean"], ["Mean conversion rate (%)"],
                    "", average_title,
                    output_dir / "estimated_conversion_mean_rank.pdf", single_panel=True,
                )
    if largest_conversion_only:
        largest_point = float(largest["x_value"])
        # Keep the optional method-average figure on its original set of sizes.
        panels = {"": {method: panels_by_size.get(largest_point, {})
                       for method, panels_by_size in scores_by_size.items()}}
        title = _rank_title(f"Estimated {RATE_LABELS[target]} (%) and rank", [largest],
                            experiment_title, show_target=False)
        n = cohort_count(largest)
        title += f"\nN = {n:,}" if n is not None else f"\nSample fraction = {largest_point:.0%}"
    _plot_outcome_rank_grid(panels, points, labels, xlabel, title, output, single_panel=across_sizes,
                            panel_titles=methods)


def _plot_outcome_rank_grid(panels, points, labels, xlabel, title, output, *,
                            single_panel, panel_titles=None):
    ranks_by_algo = {}
    ranked_panels = {}
    for method, panel in panels.items():
        ranked_panels[method] = {}
        for point, scores in panel.items():
            ranks = ranks_from_scores(scores, dense=True)
            ranked_panels[method][point] = {algo: (100 * scores[algo], rank) for algo, rank in ranks.items()}
            for algo, rank in ranks.items():
                ranks_by_algo.setdefault(algo, []).append(rank)
    if not ranks_by_algo:
        return
    if single_panel and output.name == "estimated_conversion_rank.pdf" and "dr" in points:
        aipw_scores = ranked_panels[""].get("dr", {})
        algos = sorted(ranks_by_algo,
                       key=lambda algo: (-aipw_scores.get(algo, (-np.inf,))[0], algo_display(algo)))
    else:
        algos = sorted(ranks_by_algo,
                       key=lambda algo: (np.mean(ranks_by_algo[algo]), algo_display(algo)))
    configure_style()
    layout = (1, 1) if single_panel else ((len(panel_titles) + 1) // 2, 2)
    if single_panel:
        width = max(6.5, 1.3 * len(points) + 3)
        height = max(5, 0.44 * len(algos) + 1.6)
    else:
        width = max(9, 1.65 * len(points) + 4)
        height = layout[0] * max(2.5, 0.44 * len(algos) + 1.2)
    fig, axes = plt.subplots(
        *layout, figsize=(width, height), squeeze=False,
        layout="constrained",
    )
    _draw_rank_heading(fig, title)
    das_rows = {i for i, algo in enumerate(algos) if algo == DAST_KEY or algo.startswith("dast-")}
    panel_titles = {"": ""} if single_panel else panel_titles
    for ax, (method, title) in zip(axes.flat, panel_titles.items()):
        ax.set_title(title, fontweight="bold")
        if not ranked_panels[method]:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
            continue
        ax.set(xlim=(-.5, len(points) - .5), ylim=(len(algos) - .5, -.5))
        for row, algo in enumerate(algos):
            is_das = row in das_rows
            background = "#FFF1DE" if is_das else ("#F2F5F8" if row % 2 == 0 else "white")
            ax.axhspan(row - .5, row + .5, facecolor=background, edgecolor="none")
            for col, point in enumerate(points):
                scores = ranked_panels[method].get(point, {})
                if algo not in scores:
                    continue
                rate, rank = scores[algo]
                ax.text(col, row, f"{rate:.4f}%\n#{rank:g}", ha="center", va="center",
                        fontsize=12, linespacing=1.0, color="#974500" if is_das else "#233445",
                        fontweight="bold" if is_das else "normal")
        for spine in ax.spines.values():
            spine.set_color("#C8D3DB")
        ax.set_xticks(np.arange(len(points)), labels)
        ax.tick_params(axis="x", labelsize=15, pad=6)
        ax.set_yticks(np.arange(len(algos)), [algo_display(algo) for algo in algos])
        for row in das_rows:
            label = ax.get_yticklabels()[row]
            label.set_fontweight("bold")
            label.set_color("#974500")
        ax.set_xlabel(xlabel, fontsize=17, labelpad=8)
        ax.grid(False, which="both", axis="both")
    for ax in list(axes.flat)[len(panel_titles):]:
        ax.set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def mean_rank_score(values: list[float], trim_per_tail: int = 0) -> float:
    if trim_per_tail > 0 and len(values) > 2 * trim_per_tail:
        values = sorted(values)[trim_per_tail:-trim_per_tail]
    return float(np.mean(values)) if values else float("nan")


def mean_score_at_point(
    results: list[dict],
    algo: str,
    method: str,
    trim_per_tail: int = 0,
    min_sims: int = 1,
) -> float:
    vals: list[float] = []
    for run in results:
        if method in ("stz", "stz_vr"):
            v = matched_action_value(run, algo, variance_reduced=method == "stz_vr")
        else:
            block = run.get(algo)
            if not isinstance(block, dict) or method not in block:
                continue
            raw = block[method]
            if isinstance(raw, (int, float)):
                v = float(raw)
            else:
                continue
        if np.isfinite(v):
            vals.append(v)
    return mean_rank_score(vals, trim_per_tail) if len(vals) >= min_sims else float("nan")


def ranks_from_scores(scores: dict[str, float], *, dense: bool = False) -> dict[str, float]:
    """Rank higher scores first, using dense or averaged ranks for ties."""
    items = [(a, s) for a, s in scores.items() if np.isfinite(s)]
    if not items:
        return {}
    items.sort(key=lambda t: t[1], reverse=True)
    ranks: dict[str, float] = {}
    group_rank = 1
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and np.isclose(items[j + 1][1], items[i][1]):
            j += 1
        rank = group_rank if dense else 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[items[k][0]] = float(rank)
        i = j + 1
        group_rank += 1
    return ranks


def collect_pointwise_ranks(
    experiments: list[dict],
    methods: list[str],
    trim_per_tail: int = 0,
    min_sims: int = 1,
) -> tuple[list[str], list[tuple[float, dict[str, dict[str, float]]]]]:
    """Return (algos, [(sample_frac, {method: {algo: rank}}), ...])."""
    algos = discover_algorithms(experiments[0]["results"])
    for exp in experiments[1:]:
        for a in discover_algorithms(exp["results"]):
            if a not in algos:
                algos.append(a)

    point_ranks: list[tuple[float, dict[str, dict[str, float]]]] = []
    for exp in experiments:
        results = exp["results"]
        by_method: dict[str, dict[str, float]] = {}
        for method in methods:
            scores = {a: mean_score_at_point(results, a, method, trim_per_tail, min_sims) for a in algos}
            by_method[method] = ranks_from_scores(scores)
        point_ranks.append((float(exp["x_value"]), by_method))
    return algos, point_ranks


def average_ranks_over_sample_sizes(
    point_ranks: list[tuple[float, dict[str, dict[str, float]]]],
    algos: list[str],
    methods: list[str],
) -> dict[str, dict[str, float]]:
    """mean_rank[method][algo] = average rank across sample-size points."""
    mean_rank: dict[str, dict[str, float]] = {m: {} for m in methods}
    for method in methods:
        for a in algos:
            vals = [
                by_m[method][a]
                for _, by_m in point_ranks
                if method in by_m and a in by_m[method]
            ]
            mean_rank[method][a] = float(np.mean(vals)) if vals else float("nan")
    return mean_rank


def average_ranks_over_methods(
    point_ranks: list[tuple[float, dict[str, dict[str, float]]]],
    algos: list[str],
    methods: list[str],
    *,
    require_all_methods: bool = False,
) -> tuple[list[float], dict[str, list[float]]]:
    """
    For each sample-size point, average ranks across evaluation methods.

    Returns (x_values, mean_rank_by_algo) where mean_rank_by_algo[algo][j]
    is the method-averaged rank at x_values[j].
    """
    x_values = [x for x, _ in point_ranks]
    mean_by_algo: dict[str, list[float]] = {a: [] for a in algos}
    for _, by_m in point_ranks:
        for a in algos:
            vals = [
                by_m[m][a]
                for m in methods
                if m in by_m and a in by_m[m] and np.isfinite(by_m[m][a])
            ]
            complete = len(vals) == len(methods)
            if vals and (complete or not require_all_methods):
                mean_by_algo[a].append(float(np.mean(vals)))
            else:
                mean_by_algo[a].append(float("nan"))
    return x_values, mean_by_algo


def display_sample_size_k(sample_frac: float, dataset: str | None, sample_sizes=None) -> float:
    if sample_sizes and sample_frac in sample_sizes:
        return sample_sizes[sample_frac] / 1000.0
    base = _DATASET_BASE_N.get(str(dataset or "").lower())
    if base is not None:
        return (base * float(sample_frac)) / 1000.0
    return 100.0 * float(sample_frac)


def _format_n_tick(value: float, _pos=None) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def algo_display(algo: str) -> str:
    if algo == DAST_KEY:
        return DAST_LABEL
    return baseline_label(algo)


def algo_color(algo: str):
    if algo == DAST_KEY:
        return to_rgba(DAST_COLOR)
    return to_rgba(baseline_color(algo))


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "axes.labelweight": "bold",
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
        }
    )


def _order_algos_by_mean_rank(
    algos: list[str], ranks_by_algo: dict[str, list[float]], *, require_all: bool = False,
) -> list[str]:
    """Order rows by their mean rank and put unavailable means last."""
    scores = {}
    for algo in algos:
        ranks = np.asarray(ranks_by_algo[algo])
        available = ranks[np.isfinite(ranks)]
        if available.size and (not require_all or available.size == ranks.size):
            scores[algo] = float(available.mean())
        else:
            scores[algo] = float("inf")
    return sorted(algos, key=lambda a: (scores[a], algo_display(a)))


def _order_algos_by_mean_method_rank(
    algos: list[str], mean_rank: dict[str, dict[str, float]],
) -> list[str]:
    ranks_by_algo = {
        algo: [method_ranks.get(algo, np.nan) for method_ranks in mean_rank.values()]
        for algo in algos
    }
    return _order_algos_by_mean_rank(algos, ranks_by_algo, require_all=True)


def _rank_title(heading, experiments, experiment_title, *, show_target=True):
    params = experiments[0]["params"]
    dataset = str(params.get("dataset", "")).replace("_", " ").title()
    target = str(params.get("target_col", "")).replace("_", " ")
    context = " ".join(part for part in (dataset, target if show_target else "") if part)
    lines = [f"{heading} on {context}" if context else heading]
    if model := params.get("mu_model_type"):
        folds = params.get("mu_crossfit_folds")
        lines.append(f"μ = {model}" + (f" ({folds}-fold cross-fit)" if folds else ""))
    notes = []
    if any((exp["params"].get("data_split") or {}).get("includes_tuning_rows") for exp in experiments):
        notes.append("Full-cohort tier includes tuning rows")
    if "Partial results" in (experiment_title or ""):
        notes.append("Partial results")
    if notes:
        lines.append(" · ".join(notes))
    return "\n".join(lines)


def _draw_rank_heading(fig, title):
    height = fig.get_figheight()
    offset = 0.12
    for i, line in enumerate(title.splitlines()):
        fig.text(0.5, 1 - offset / height, line, ha="center", va="top",
                 fontsize=17 if i == 0 else 14 if line.startswith("μ =") else 12,
                 fontweight="bold" if i == 0 else "normal")
        offset += 0.32 if i == 0 else 0.26
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - offset / height))


def _draw_rank_heatmap(
    mat: np.ndarray,
    *,
    row_labels: list[str],
    col_labels: list[str],
    order: list[str],
    xlabel: str,
    title: str,
    rotate_xticks: bool,
    out_stem: Path,
) -> list[Path]:
    configure_style()
    n_cols = mat.shape[1]
    fig_w = max(7.2, 0.55 * n_cols + 3.5)
    fig, ax = plt.subplots(figsize=(fig_w, max(5.6, 0.30 * len(order) + 1.9)), layout="constrained")
    cmap = plt.cm.RdYlGn_r
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=1, vmax=len(order))

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(len(order)))
    ax.grid(False, which="both", axis="both")
    if rotate_xticks:
        ax.set_xticklabels(col_labels, rotation=40, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels(col_labels)
    ax.set_yticklabels(row_labels, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Algorithm")
    _draw_rank_heading(fig, title)

    mid = 0.5 * (1 + len(order))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if not np.isfinite(val):
                continue
            # Pale yellow / light cells need black text (luminance, not rank mid).
            rgba = cmap((float(val) - 1.0) / max(len(order) - 1, 1))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = "black" if lum >= 0.55 else "white"
            weight = "bold" if order[i] == DAST_KEY else "normal"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9 if n_cols > 6 else 10,
                fontweight=weight,
            )

    for tick_label, algo in zip(ax.get_yticklabels(), order):
        if algo == DAST_KEY:
            tick_label.set_fontweight("bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Rank (1 = best)", fontweight="bold")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("pdf",):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        saved.append(out)
    plt.close(fig)
    return saved


def plot_mean_ranks_by_method(
    algos: list[str],
    mean_rank: dict[str, dict[str, float]],
    method_labels: dict[str, str],
    *,
    out_stem: Path,
    title: str,
) -> list[Path]:
    """Figure A: x = evaluation methods; ranks averaged over sample sizes."""
    methods = list(mean_rank.keys())
    order = _order_algos_by_mean_method_rank(algos, mean_rank)
    mat = np.array(
        [[mean_rank[m].get(a, np.nan) for m in methods] for a in order],
        dtype=float,
    )
    return _draw_rank_heatmap(
        mat,
        row_labels=[algo_display(a) for a in order],
        col_labels=[method_labels[m] for m in methods],
        order=order,
        xlabel="Evaluation Method",
        title=title,
        rotate_xticks=False,
        out_stem=out_stem,
    )


def plot_mean_ranks_by_sample_size(
    algos: list[str],
    x_values: list[float],
    mean_by_algo: dict[str, list[float]],
    *,
    dataset: str | None,
    out_stem: Path,
    title: str,
    sample_sizes=None,
) -> list[Path]:
    """Figure B: x = sample size; ranks averaged over evaluation methods."""
    order = _order_algos_by_mean_rank(algos, mean_by_algo)
    mat = np.array(
        [[mean_by_algo[a][j] for j in range(len(x_values))] for a in order],
        dtype=float,
    )
    xs_disp = [display_sample_size_k(x, dataset, sample_sizes) for x in x_values]
    col_labels = [_format_n_tick(v) for v in xs_disp]
    xlabel = (
        r"Sample size $N$ ($\times 10^{3}$)"
        if dataset and str(dataset).lower() in _DATASET_BASE_N
        else "Sample fraction (%)"
    )
    return _draw_rank_heatmap(
        mat,
        row_labels=[algo_display(a) for a in order],
        col_labels=col_labels,
        order=order,
        xlabel=xlabel,
        title=title,
        rotate_xticks=True,
        out_stem=out_stem,
    )


def save_rank_data(algos, mean_rank, x_values, mean_by_algo, *, dataset, out_a, out_b, sample_sizes=None):
    """Store both heatmaps' exact cell values in one readable CSV."""
    rows = []
    order_a = _order_algos_by_mean_method_rank(algos, mean_rank)
    order_b = _order_algos_by_mean_rank(algos, mean_by_algo)
    for method, values in mean_rank.items():
        for i, algo in enumerate(order_a):
            rows.append(dict(figure_stem=out_a.name, algorithm=algo,
                             algorithm_label=algo_display(algo), row_order=i + 1,
                             evaluation_method=method, sample_frac="", sample_size="",
                             mean_rank=values[algo]))
    for j, fraction in enumerate(x_values):
        for i, algo in enumerate(order_b):
            size = (int(round(display_sample_size_k(fraction, dataset, sample_sizes) * 1000))
                    if dataset in _DATASET_BASE_N else "")
            rows.append(dict(figure_stem=out_b.name, algorithm=algo,
                             algorithm_label=algo_display(algo), row_order=i + 1,
                             evaluation_method="average_over_methods",
                             sample_frac=round(fraction, 12), sample_size=size,
                             mean_rank=mean_by_algo[algo][j]))
    path = out_a.parent / "rank_data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--exp-dir",
        required=True,
        help="Directory with sample_frac_*.pkl (+ optional *_stz.pkl sidecars).",
    )
    p.add_argument(
        "--out-stem",
        default=None,
        help=(
            "Stem for figure A (default: <exp-dir>/mean_rank_sample_frac). "
            "Figure B is written as <stem>_by_sample_size."
        ),
    )
    p.add_argument("--remove-extreme", nargs="?", const=1, default=0, type=int, metavar="N",
                   help="Trim N policy values from each tail before ranking (default with flag: 1)")
    args = p.parse_args()
    if args.remove_extreme < 0:
        p.error("--remove-extreme requires a nonnegative integer")
    return args


def main() -> None:
    args = parse_args()
    exp_dir = Path(args.exp_dir).expanduser().resolve()
    experiments = load_sample_frac_experiments(exp_dir)
    if not experiments:
        raise SystemExit(f"No sample_frac pickles found under {exp_dir}")

    out_stem = Path(args.out_stem).expanduser().resolve() if args.out_stem else (
        exp_dir / "mean_rank_sample_frac"
    )
    plot_experiment_rankings(experiments, out_stem, trim_per_tail=args.remove_extreme)
    plot_outcome_rate_ranks(experiments, out_stem.parent, "sample_frac", trim_per_tail=args.remove_extreme)


def plot_experiment_rankings(
    experiments: list[dict], out_a: Path, *, experiment_title: str | None = None,
    method_specs: tuple[tuple[str, str], ...] = METHOD_SPECS,
    trim_per_tail: int = 0,
    min_sims: int = 1,
    require_all_methods: bool = False,
) -> None:
    """Draw both ranking figures from an already loaded sample-size sweep."""
    _check_partitions(experiments, "sample_frac")
    methods = [m for m, _ in method_specs]
    method_labels = dict(method_specs)
    algos, point_ranks = collect_pointwise_ranks(experiments, methods, trim_per_tail, min_sims)
    mean_rank = average_ranks_over_sample_sizes(point_ranks, algos, methods)
    x_values, mean_by_algo = average_ranks_over_methods(
        point_ranks, algos, methods, require_all_methods=require_all_methods,
    )
    dataset = experiments[0]["params"].get("dataset")
    sample_sizes = {}
    for exp in experiments:
        size = _sample_size(exp)
        if size is not None:
            sample_sizes[exp["x_value"]] = size

    print(f"[INFO] {len(experiments)} sample_frac points, {len(algos)} algorithms")
    print("[INFO] Figure A — mean rank over sample sizes (by eval method):")
    for method, label in method_specs:
        ordered = sorted(algos, key=lambda a: mean_rank[method].get(a, 1e9))
        summary = ", ".join(
            f"{algo_display(a)}={mean_rank[method][a]:.2f}" for a in ordered[:5]
        )
        print(f"  {label}: top {summary}")

    print("[INFO] Figure B — mean rank over eval methods (by sample size):")
    for j, x in enumerate(x_values):
        scores = {a: mean_by_algo[a][j] for a in algos}
        ordered = sorted(algos, key=lambda a: scores.get(a, 1e9))
        n_k = display_sample_size_k(x, dataset, sample_sizes)
        summary = ", ".join(
            f"{algo_display(a)}={scores[a]:.2f}" for a in ordered[:5]
        )
        print(f"  N={_format_n_tick(n_k)}k: top {summary}")

    out_b = out_a.with_name(out_a.name + "_by_sample_size")

    save_rank_data(algos, mean_rank, x_values, mean_by_algo,
                   dataset=dataset, out_a=out_a, out_b=out_b, sample_sizes=sample_sizes)

    plot_mean_ranks_by_method(
        algos,
        mean_rank,
        method_labels,
        out_stem=out_a,
        title=_rank_title("Mean algorithm rank by evaluation method", experiments, experiment_title)
        + "\nAveraged across sample sizes",
    )
    average_title = _rank_title("Mean algorithm rank by sample size", experiments, experiment_title)
    if require_all_methods:
        average_title += "\nAveraged across " + ", ".join(method_labels.values())
    else:
        average_title += "\nAveraged across evaluation methods"
    plot_mean_ranks_by_sample_size(
        algos,
        x_values,
        mean_by_algo,
        dataset=str(dataset) if dataset is not None else None,
        out_stem=out_b,
        title=average_title,
        sample_sizes=sample_sizes,
    )


if __name__ == "__main__":
    main()
