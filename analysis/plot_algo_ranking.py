"""
Algorithm ranking heatmaps for sample_frac sweeps.

At each sample_frac point and evaluation method:
  1. score each algorithm by its mean metric over runs
  2. rank algorithms (1 = best)

Two figures:
  (A) mean_rank_sample_frac — average ranks over sample sizes; x = eval methods
  (B) mean_rank_by_sample_size — average ranks over eval methods; x = sample size

Saves a PDF for each heatmap and a shared rank_data.csv. Conversion
sweeps also get a heatmap with absolute conversion and rank in each cell.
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

from cohort_split import comparable_sample_splits, sample_sweep_fraction
from plot_style import baseline_color, baseline_label, to_rgba  # noqa: E402
from stz import matched_action_value  # noqa: E402

DAST_KEY = "dast"
DAST_LABEL = "DAS"
DAST_COLOR = "#000000"
SKIP_KEYS = {"seed", "implementation", "random"}

METHOD_SPECS = (
    ("dual_dr", "Mixed"),
    ("dm", "Direct Method"),
    ("ipw", "IPW"),
    ("stz", "Matched-Action"),
)

EXP_DEC_METHOD_SPECS = (
    ("ipw", "IPW"),
    ("dr", "AIPW"),
    ("stz", "Matched Action"),
    ("dm", "DM"),
    ("dual_dr", "Mixed"),
)

_DATASET_BASE_N = {
    "hillstrom": 64_000,
    "criteo": 1_397_960,
}
CONVERSION_METHODS = {"ipw": "IPW", "aipw": "AIPW", "stz": "STZ", "stz_vr": "STZ-VR"}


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


def factual_mean(run: dict, algo: str) -> float:
    """Restricting-style absolute score: mean(y | D == a_algo)."""
    return matched_action_value(run, algo)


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


def plot_conversion_ranks(
    experiments: list[dict], output: Path, sweep_kind: str, *, experiment_title: str | None = None,
    aipw_only: bool = False,
) -> None:
    """Plot each estimator's absolute conversion and rank on shared seeds."""
    _check_partitions(experiments, sweep_kind)
    methods = {"aipw": "AIPW"} if aipw_only else CONVERSION_METHODS
    panels = {method: {} for method in methods}
    sizes = {}
    for experiment in experiments:
        params = experiment["params"]
        if params.get("target_col") != "conversion":
            continue
        runs = experiment["results"]
        point = float(experiment["x_value"])
        if sweep_kind == "sample_frac":
            size = _sample_size(experiment)
            if size is not None:
                sizes[point] = size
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
                if by_seed:
                    values_by_algo[algo] = by_seed
            if not values_by_algo:
                continue
            seeds = sorted(set.intersection(*(set(values) for values in values_by_algo.values())))
            if not seeds:
                print(f"[WARN] No shared seeds for {method} at {sweep_kind}={experiment['x_value']}")
                continue
            scores = {
                algo: np.mean([values[seed] for seed in seeds])
                for algo, values in values_by_algo.items()
            }
            ranks = ranks_from_scores(scores)
            panels[method][point] = {algo: (100 * scores[algo], rank) for algo, rank in ranks.items()}

    points = sorted({point for panel in panels.values() for point in panel})
    if not points:
        return
    ranks_by_algo = {}
    for panel in panels.values():
        for scores in panel.values():
            for algo, (_, rank) in scores.items():
                ranks_by_algo.setdefault(algo, []).append(rank)
    algos = sorted(ranks_by_algo, key=lambda algo: (np.mean(ranks_by_algo[algo]), algo_display(algo)))
    dataset = experiments[0]["params"]["dataset"]
    if sweep_kind == "sample_frac":
        labels = [f"{_format_n_tick(display_sample_size_k(point, dataset, sizes))}k" for point in points]
        xlabel = "Sample size"
    elif sweep_kind == "treatment_cost":
        labels = [f"{1000 * point:g}" for point in points]
        xlabel = r"Treatment cost ($\times 10^{-3}$)"
    else:
        labels = [f"{point:.0%}" for point in points]
        xlabel = "Pilot fraction"

    configure_style()
    layout = (1, 1) if aipw_only else (2, 2)
    width = max(6.5, 1.3 * len(points) + 3) if aipw_only else max(9, 1.65 * len(points) + 4)
    height = max(5, 0.37 * len(algos) + 1.6) if aipw_only else max(5, 0.63 * len(algos) + 2.4)
    fig, axes = plt.subplots(
        *layout, figsize=(width, height), squeeze=False,
        layout="constrained",
    )
    fig.suptitle(f"{experiment_title or dataset.title()} · Estimated conversion (%) and rank", fontweight="bold")
    cmap = plt.get_cmap("RdYlGn_r")
    for ax, (method, title) in zip(axes.flat, methods.items()):
        ax.set_title(title, fontweight="bold")
        if not panels[method]:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
            continue
        rank_matrix = np.full((len(algos), len(points)), np.nan)
        for col, point in enumerate(points):
            scores = panels[method].get(point, {})
            for row, algo in enumerate(algos):
                if algo not in scores:
                    continue
                conversion, rank = scores[algo]
                rank_matrix[row, col] = rank
                color = cmap((rank - 1) / max(1, len(algos) - 1))
                luminance = np.dot(color[:3], (0.299, 0.587, 0.114))
                ax.text(col, row, f"{conversion:.4f}%\n#{rank:g}", ha="center", va="center",
                        fontsize=8, color="black" if luminance >= 0.55 else "white")
        ax.imshow(rank_matrix, aspect="auto", cmap=cmap, vmin=1, vmax=max(2, len(algos)))
        ax.set_xticks(np.arange(len(points)), labels)
        ax.set_yticks(np.arange(len(algos)), [algo_display(algo) for algo in algos])
        for label, algo in zip(ax.get_yticklabels(), algos):
            if algo == DAST_KEY:
                label.set_fontweight("bold")
        ax.set_xlabel(xlabel)
        ax.grid(False, which="both", axis="both")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {output}")


def mean_score_at_point(
    results: list[dict],
    algo: str,
    method: str,
) -> float:
    vals: list[float] = []
    for run in results:
        if method in ("stz", "stz_vr"):
            v = factual_mean(run, algo)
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
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def ranks_from_scores(scores: dict[str, float]) -> dict[str, float]:
    """Higher score → better → rank 1. Ties get average ranks."""
    items = [(a, s) for a, s in scores.items() if np.isfinite(s)]
    if not items:
        return {}
    items.sort(key=lambda t: t[1], reverse=True)
    ranks: dict[str, float] = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and np.isclose(items[j + 1][1], items[i][1]):
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[items[k][0]] = float(avg_rank)
        i = j + 1
    return ranks


def collect_pointwise_ranks(
    experiments: list[dict],
    methods: list[str],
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
            scores = {a: mean_score_at_point(results, a, method) for a in algos}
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
            mean_by_algo[a].append(float(np.mean(vals)) if vals else float("nan"))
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


def _order_algos_by_ref(
    algos: list[str],
    ref_scores: dict[str, float],
) -> list[str]:
    return sorted(
        algos,
        key=lambda a: (ref_scores.get(a, 1e9), algo_display(a)),
    )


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
    fig, ax = plt.subplots(figsize=(fig_w, max(5.2, 0.30 * len(order) + 1.4)))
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
    ax.set_title(title, pad=12)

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

    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("pdf",):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        print(f"[OK] Saved: {out}")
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
    order = _order_algos_by_ref(algos, mean_rank[methods[0]])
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
    # Order by mean rank at the largest sample size (problematic regime).
    last_scores = {
        a: mean_by_algo[a][-1] if mean_by_algo[a] else 1e9 for a in algos
    }
    order = _order_algos_by_ref(algos, last_scores)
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
    order_a = _order_algos_by_ref(algos, mean_rank[next(iter(mean_rank))])
    order_b = _order_algos_by_ref(algos, {a: mean_by_algo[a][-1] for a in algos})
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
    print(f"[OK] Saved: {path}")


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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = Path(args.exp_dir).expanduser().resolve()
    experiments = load_sample_frac_experiments(exp_dir)
    if not experiments:
        raise SystemExit(f"No sample_frac pickles found under {exp_dir}")

    out_stem = Path(args.out_stem).expanduser().resolve() if args.out_stem else (
        exp_dir / "mean_rank_sample_frac"
    )
    plot_experiment_rankings(experiments, out_stem)
    plot_conversion_ranks(experiments, out_stem.with_name("estimated_conversion_rank.pdf"), "sample_frac")


def plot_experiment_rankings(
    experiments: list[dict], out_a: Path, *, experiment_title: str | None = None,
    method_specs: tuple[tuple[str, str], ...] = METHOD_SPECS,
) -> None:
    """Draw both ranking figures from an already loaded sample-size sweep."""
    _check_partitions(experiments, "sample_frac")
    methods = [m for m, _ in method_specs]
    method_labels = dict(method_specs)
    algos, point_ranks = collect_pointwise_ranks(experiments, methods)
    mean_rank = average_ranks_over_sample_sizes(point_ranks, algos, methods)
    x_values, mean_by_algo = average_ranks_over_methods(point_ranks, algos, methods)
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
    title_prefix = f"{experiment_title}\n" if experiment_title else ""

    save_rank_data(algos, mean_rank, x_values, mean_by_algo,
                   dataset=dataset, out_a=out_a, out_b=out_b, sample_sizes=sample_sizes)

    plot_mean_ranks_by_method(
        algos,
        mean_rank,
        method_labels,
        out_stem=out_a,
        title=title_prefix + "Mean Algorithm Rank (lower is better)",
    )
    plot_mean_ranks_by_sample_size(
        algos,
        x_values,
        mean_by_algo,
        dataset=str(dataset) if dataset is not None else None,
        out_stem=out_b,
        title=title_prefix + "Mean Algorithm Rank across Evaluation Methods (lower is better)",
        sample_sizes=sample_sizes,
    )


if __name__ == "__main__":
    main()
