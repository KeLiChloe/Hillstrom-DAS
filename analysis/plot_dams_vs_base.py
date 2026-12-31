"""Compare DAST vs base segmenters and vs their DAMS variants.

Y-axis matches plot_trend.py: DAS improvement ratio
  (V_dast - V_comp) / V_comp * 100

Default layout (main text): one stacked bar per family
  - total height  = gap vs standard model selection  (i)
  - bottom segment = part of that gap closed by DAMS (ii)
  - top segment    = remaining gap vs Segmentation+DAMS

Appendix layout (--layout side_by_side): two bars per family
  (DAS improvement vs base vs vs +DAMS).

Example:
  python analysis/plot_dams_vs_base.py \\
    exp_aug/ablation/criteo/conversion/lightgbm_reg/sample_frac_005.pkl
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

_ANALYSIS_DIR = Path(__file__).resolve().parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

from improvement_ratio import das_improvement_ratio
from plot_style import baseline_color, baseline_label, to_rgba  # noqa: E402
from stz import STZ_VR, STZ_basic  # noqa: E402

DAST_ALGO = "dast"

PAIRS = (
    ("kmeans", "kmeans_dams"),
    ("gmm", "gmm_dams"),
    ("clr", "clr_dams"),
    ("mst", "mst-dams"),
)

EVAL_METHODS = ("dr",)
STZ_EVAL_METHODS = {
    "stz": STZ_basic,
    "stz_vr": STZ_VR,
}
EVAL_TITLES = {
    "dr": "AIPW",
    "ipw": "IPW",
    "dm": "Direct Method",
    "stz": "Matched-Action",
    "stz_vr": "Matched-Action-VR",
}

# Neutral legend swatches (bars keep per-algo colors).
_LEGEND_GRAY = "#9E9E9E"


def configure_plot_style() -> None:
    """Match analysis/plot_trend.py typography (Times / STIX serif)."""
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


def _pkl_load(path: Path):
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, gzip.BadGzipFile):
        with open(path, "rb") as f:
            return pickle.load(f)


def resolve_main_pkl(path: Path) -> Path:
    """Accept a main experiment pkl (reject *_stz.pkl)."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Not a file: {path}")
    if path.suffix != ".pkl":
        raise ValueError(f"Expected a .pkl file, got: {path}")
    if path.stem.endswith("_stz"):
        raise ValueError(
            f"Pass the main experiment pkl, not the STZ sidecar: {path.name}"
        )
    return path


def mean_ci(vals: np.ndarray) -> tuple[float, float, float, int]:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(vals.mean())
    if n == 1:
        return mean, mean, mean, 1
    se = float(stats.sem(vals, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    return mean, mean - half, mean + half, n


def mean_gap_summary(runs, pairs, ref, *, methods, min_sims, trim_per_tail):
    """Average total improvement and remaining gap equally across evaluation methods."""
    from analysis.plot_trend import mean_lift_across_methods, safe_get_value

    seeds = [run["seed"] for run in runs]
    summaries = {}
    for base, dams in pairs:
        method_ratios = []
        for method in methods:
            ratios = []
            for run in runs:
                if method == "stz_vr":
                    total = STZ_VR(run, ref, base)
                    gain = STZ_VR(run, dams, base)
                else:
                    standard = safe_get_value(run, base, method)
                    total = das_improvement_ratio(safe_get_value(run, ref, method), standard)
                    gain = das_improvement_ratio(safe_get_value(run, dams, method), standard)
                # Keep the decomposition additive for the pair-specific STZ-VR estimator.
                ratios.append((total, total - gain))
            values = np.asarray(ratios, dtype=float).reshape(-1, 2)
            frame = pd.DataFrame(values, index=seeds, columns=["total", "remaining"])
            frame = frame.loc[np.isfinite(values).all(axis=1)]
            if len(frame) < min_sims:
                break
            if trim_per_tail and len(frame) > 2 * trim_per_tail:
                frame = frame.sort_values("total", kind="stable").iloc[trim_per_tail:-trim_per_tail]
            method_ratios.append(frame)
        else:
            summaries[base] = []
            for column in ("total", "remaining"):
                mean, half_width, n = mean_lift_across_methods([frame[column] for frame in method_ratios])
                summaries[base].append((mean, mean - half_width, mean + half_width, n))
    return summaries


def plot_gap_decomposition(panels, ref_label, output, *, params, method_labels):
    """Show the total DAS improvement and the remaining gap."""
    from analysis.plot_trend import format_plot_title

    factors = list(dict.fromkeys(algo for _, panel in panels for algo in panel))
    height = 1.65 + len(panels) * (1.05 + 0.39 * len(factors))
    fig, axes = plt.subplots(
        len(panels), 2, sharex=True, sharey=True, squeeze=False, layout="constrained",
        figsize=(8.6, height),
    )
    columns = (
        (0, "Total DAS improvement\nDAS vs. comparator with standard criteria", "#3B4656"),
        (1, "Remaining DAS gap\nDAS vs. comparator with DAMS", "#B3262D"),
    )
    ticks = np.arange(len(factors))
    for row_index, (size, panel) in enumerate(panels):
        if len(panels) > 1:
            axes[row_index, 0].set_ylabel(f"N = {size:,}", fontweight="bold", fontsize=13, labelpad=14)
        for ax, (stat_index, title, color) in zip(axes[row_index], columns):
            ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
            for y, algo in zip(ticks, factors):
                if algo not in panel:
                    continue
                mean, low, high, n = panel[algo][stat_index]
                ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]] if n > 1 else None,
                            fmt="o", markersize=5, capsize=3, color=color, zorder=3)
                ax.annotate(f"{mean:+.2f}%", (mean, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", va="bottom", fontsize=11, color=color)
            ax.set_yticks(ticks, [pair_family(algo) for algo in factors], fontsize=12)
            ax.tick_params(axis="x", labelbottom=row_index == len(panels) - 1)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(len(factors) - 0.45, -0.65)
            ax.grid(axis="x", linestyle=":", color="0.86")
            ax.grid(False, axis="y")
            ax.margins(x=0.16)
            sns.despine(ax=ax, left=True, bottom=row_index != len(panels) - 1)
            if row_index == 0:
                ax.set_title(title, fontsize=13, color=color, pad=9)
    dataset, outcome = format_plot_title(params).split(" – ", 1)
    title = f"{ref_label} ablation on {dataset} {outcome.lower()}"
    fig.text(0.5, 1 - 0.12 / height, title, ha="center", va="top", fontsize=20, fontweight="bold")
    if model := params.get("mu_model_type"):
        fig.text(0.5, 1 - 0.49 / height, f"μ = {model}", ha="center", va="top", fontsize=15)
    if len(panels) == 1:
        evaluation = method_labels[0] if len(method_labels) == 1 else f"Averaged across {', '.join(method_labels)}"
        fig.text(0.5, 1 - 0.78 / height, f"N = {panels[0][0]:,} · {evaluation}",
                 ha="center", va="top", fontsize=12)
    fig.supxlabel("Mean improvement ratio (%)", fontsize=14, fontweight="bold")
    counts = [stats[0][3] for _, panel in panels for stats in panel.values()]
    minimum = min(counts)
    unit = "comparator" if len(method_labels) == 1 else "method and comparator"
    note = f"At least {minimum} paired {'run' if minimum == 1 else 'runs'} per {unit}"
    fig.text(0.5, -0.015, note, ha="center", va="top", fontsize=10)
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.965 - 1.04 / height))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_runs(pkl_path: Path, min_sims: int) -> tuple[list[dict], dict]:
    data = _pkl_load(pkl_path)
    if not isinstance(data, dict) or "results" not in data:
        raise RuntimeError(f"Unexpected pickle format: {pkl_path}")
    results = data["results"]
    if len(results) < min_sims:
        raise RuntimeError(
            f"{pkl_path.name}: {len(results)} sims < min_sims={min_sims}"
        )
    params = dict(data.get("params", {}))
    runs = [
        run
        for run in results
        if isinstance(run, dict) and DAST_ALGO in run
    ]
    if not runs:
        raise RuntimeError(f"No runs with DAST in {pkl_path}")
    return runs, params


def available_pairs(runs: list[dict]) -> list[tuple[str, str]]:
    keys: set[str] = set()
    for run in runs:
        keys |= set(run.keys())
    pairs = []
    for base, dams in PAIRS:
        matched = dams if dams in keys else dams.replace("_", "-")
        if base in keys and matched in keys:
            pairs.append((base, matched))
    return pairs


def pair_family(base: str) -> str:
    if base == "kmeans":
        return "$k$-means"
    return baseline_label(base)


def _title_with_eval(base: str, eval_method: str) -> str:
    label = EVAL_TITLES.get(eval_method, eval_method).strip()
    return f"{base} ({label})" if label else base


def attach_stz_sidecar(runs: list[dict], pkl_path: Path) -> int:
    """Attach implementation blocks from the sibling *_stz.pkl, matched by seed."""
    stz_path = pkl_path.with_name(pkl_path.stem + "_stz" + pkl_path.suffix)
    if not stz_path.is_file():
        raise FileNotFoundError(
            f"STZ eval needs the sidecar next to the main pkl: {stz_path.name}"
        )
    stz_data = _pkl_load(stz_path)
    impl_by_seed = {
        run["seed"]: run["implementation"]
        for run in stz_data.get("results", [])
        if isinstance(run, dict) and "implementation" in run and "seed" in run
    }
    attached = 0
    for run in runs:
        impl = impl_by_seed.get(run.get("seed"))
        if impl is None:
            continue
        run["implementation"] = impl
        attached += 1
    if attached == 0:
        raise RuntimeError(f"No implementation blocks matched from {stz_path.name}")
    return attached


def lifts_vs(runs: list[dict], comparator: str, eval_method: str) -> np.ndarray:
    stz_fn = STZ_EVAL_METHODS.get(eval_method)
    if stz_fn is not None:
        out = [stz_fn(r, DAST_ALGO, comparator) for r in runs]
        return np.asarray(out, dtype=float)

    out = []
    for r in runs:
        if eval_method not in r.get(DAST_ALGO, {}):
            continue
        if eval_method not in r.get(comparator, {}):
            continue
        out.append(
            das_improvement_ratio(r[DAST_ALGO][eval_method], r[comparator][eval_method])
        )
    return np.asarray(out, dtype=float)


def paired_lifts_vs(
    runs: list[dict],
    base: str,
    dams: str,
    eval_method: str,
    *,
    trim_per_tail: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Get paired lifts, optionally trimming by the per-run gap closed."""
    stz_fn = STZ_EVAL_METHODS.get(eval_method)
    base_lifts, dams_lifts = [], []
    for run in runs:
        if stz_fn is not None:
            base_lift = stz_fn(run, DAST_ALGO, base)
            dams_lift = stz_fn(run, DAST_ALGO, dams)
        else:
            if (
                eval_method not in run.get(DAST_ALGO, {})
                or eval_method not in run.get(base, {})
                or eval_method not in run.get(dams, {})
            ):
                continue
            base_lift = das_improvement_ratio(
                run[DAST_ALGO][eval_method], run[base][eval_method]
            )
            dams_lift = das_improvement_ratio(
                run[DAST_ALGO][eval_method], run[dams][eval_method]
            )
        if np.isfinite(base_lift) and np.isfinite(dams_lift):
            base_lifts.append(base_lift)
            dams_lifts.append(dams_lift)
    base_values = np.asarray(base_lifts)
    dams_values = np.asarray(dams_lifts)
    if trim_per_tail < 0:
        raise ValueError("trim_per_tail must be nonnegative")
    n = len(base_values)
    if trim_per_tail and n > 2 * trim_per_tail:
        order = np.argsort(base_values - dams_values, kind="stable")
        keep = np.ones(n, dtype=bool)
        keep[order[:trim_per_tail]] = False
        keep[order[-trim_per_tail:]] = False
        base_values, dams_values = base_values[keep], dams_values[keep]
    return base_values, dams_values


def _comparison_lifts(runs, base, dams, eval_method, trim_per_tail):
    if trim_per_tail:
        return paired_lifts_vs(runs, base, dams, eval_method, trim_per_tail=trim_per_tail)
    return lifts_vs(runs, base, eval_method), lifts_vs(runs, dams, eval_method)


def _run_count_subtitle(counts):
    lo, hi = min(counts), max(counts)
    count_text = str(lo) if lo == hi else f"{lo}–{hi}"
    return f"{count_text} runs per method"


def closed_proportion_ci(
    runs: list[dict],
    base: str,
    dams: str,
    eval_method: str,
    *,
    n_bootstrap: int = 10_000,
    trim_per_tail: int = 0,
    gap_ci_level: int = 90,
) -> tuple[float, float, float, int]:
    """Estimate the percent of the base gap closed with a paired bootstrap CI."""
    if not 0 < gap_ci_level < 100:
        raise ValueError("gap_ci_level must be between 0 and 100")
    base_lifts, dams_lifts = paired_lifts_vs(
        runs, base, dams, eval_method, trim_per_tail=trim_per_tail
    )
    n = len(base_lifts)
    if n == 0:
        return np.nan, np.nan, np.nan, 0

    base_mean = float(base_lifts.mean())
    if abs(base_mean) < 1e-12:
        return np.nan, np.nan, np.nan, n
    estimate = 100.0 * (base_mean - float(dams_lifts.mean())) / base_mean
    if n == 1:
        return estimate, np.nan, np.nan, n

    rng = np.random.default_rng(20261112)
    sample_idx = rng.integers(0, n, size=(n_bootstrap, n))
    base_means = base_lifts[sample_idx].mean(axis=1)
    dams_means = dams_lifts[sample_idx].mean(axis=1)
    valid = np.abs(base_means) >= 1e-12
    bootstrap_estimates = 100.0 * (
        base_means[valid] - dams_means[valid]
    ) / base_means[valid]
    if len(bootstrap_estimates) == 0:
        return estimate, np.nan, np.nan, n
    tail = (100 - gap_ci_level) / 2
    lower, upper = np.percentile(bootstrap_estimates, [tail, 100 - tail])
    return estimate, float(lower), float(upper), n


def format_pct(value: float) -> str:
    return f"{value:.0f}"


def _family_gap_stats(
    runs: list[dict],
    pairs: list[tuple[str, str]],
    eval_method: str,
    *,
    trim_per_tail: int = 0,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return families, gap_vs_base, remaining, closed (means only; no CI)."""
    families: list[str] = []
    base_means: list[float] = []
    dams_means: list[float] = []
    for base, dams in pairs:
        base_values, dams_values = _comparison_lifts(runs, base, dams, eval_method, trim_per_tail)
        bm, _, _, _ = mean_ci(base_values)
        dm, _, _, _ = mean_ci(dams_values)
        families.append(pair_family(base))
        base_means.append(bm)
        dams_means.append(dm)
    gap_base = np.asarray(base_means, dtype=float)
    gap_dams = np.asarray(dams_means, dtype=float)
    return families, gap_base, gap_dams, gap_base - gap_dams


def plot_das_improvement_stacked(
    runs: list[dict],
    pairs: list[tuple[str, str]],
    *,
    eval_method: str,
    out_stem: Path | None,
    n_sims: int,
    trim_per_tail: int = 0,
    gap_ci_level: int = 90,
    annotate_kmeans: bool = False,
    annotate_all: bool = False,
    ax=None,
    panel_title: str | None = None,
    sample_size: int | None = None,
) -> None:
    """Stacked bars: total = gap vs standard; bottom = closed by DAMS; top = remaining."""
    families, gap_base, remaining, closed = _family_gap_stats(
        runs, pairs, eval_method, trim_per_tail=trim_per_tail
    )
    intervals = [
        closed_proportion_ci(runs, base, dams, eval_method,
                             trim_per_tail=trim_per_tail, gap_ci_level=gap_ci_level)
        for base, dams in pairs
    ]
    x = np.arange(len(pairs), dtype=float)
    width = 0.58 if annotate_all else 0.84
    if annotate_all:
        x *= 1.08
        if len(x) == 3:
            x[0] -= 0.11
            x[-1] += 0.11

    if ax is None:
        configure_plot_style()
        if annotate_all:
            figsize = (max(7.3, 2.3 * len(pairs)), 5.5)
        else:
            figsize = (8.0, 4.0) if annotate_kmeans else (4.4, 4.0)
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.figure
    closed_colors = [
        (*to_rgba(baseline_color(d))[:3], 0.40) for _, d in pairs
    ]
    remain_colors = [to_rgba(baseline_color(b)) for b, _ in pairs]

    ax.bar(
        x,
        remaining,
        width,
        bottom=closed,
        color=remain_colors,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.bar(
        x,
        closed,
        width,
        color=closed_colors,
        edgecolor="white",
        linewidth=0.6,
        hatch="///",
    )
    ax.axhline(0.0, color="#C1121F", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(families, fontweight="bold", fontsize=14 if annotate_all else 11)
    if len(x) > 0:
        left_pad, right_pad = (0.89, 0.65) if annotate_all else (0.55, 0.55)
        ax.set_xlim(x[0] - left_pad, x[-1] + right_pad)
    ax.set_ylabel("DAS improvement ratio (%)", fontweight="bold", labelpad=8,
                  fontsize=15 if annotate_all else None)
    if annotate_all:
        ax.tick_params(axis="y", labelsize=13)
    title = _title_with_eval(
        "How Much of the DAS Advantage\nDoes DAMS Recover?"
        if annotate_all else "How Much of the DAS Advantage\nCan DAMS Alone Recover?",
        eval_method,
    )
    if panel_title or sample_size is None:
        ax.set_title(panel_title or title, loc="center", fontweight="bold",
                     fontsize=20 if annotate_all else 12, pad=9)

    # Percent-of-gap closed labels on the bottom segment when it is tall enough.
    endpoints = np.concatenate(([0.0], gap_base, closed))
    finite = endpoints[np.isfinite(endpoints)]
    ymin, ymax = float(finite.min()), float(finite.max())
    span = max(ymax - ymin, 0.5)
    ax.set_ylim(ymin - 0.05 * span if ymin < 0 else 0.0,
                ymax + (0.50 if annotate_all else 0.15) * span)
    for xi, c, g, (pct, pct_lo, pct_hi, _) in zip(x, closed, gap_base, intervals):
        if not np.isfinite(c) or not np.isfinite(pct) or g <= 1e-9:
            continue
        above_bar = c < 0.11 * span
        if above_bar and not annotate_all:
            continue
        interval = f" [{format_pct(pct_lo)}, {format_pct(pct_hi)}]%" if np.isfinite(pct_lo) and np.isfinite(pct_hi) else ""
        label = (
            f"{format_pct(pct)}%{interval}\nrecovered"
            if annotate_all else f"{format_pct(pct)}% recovered{interval}"
        )
        ax.text(
            xi,
            max(g, c) + 0.025 * span if above_bar else c / 2.0,
            label,
            ha="center",
            va="bottom" if above_bar else "center",
            fontsize=11.5 if annotate_all else 9,
            color="#1a1a1a",
            fontweight="bold",
            linespacing=1.05,
        )

    if annotate_kmeans:
        kmeans_index = next(i for i, (base, _) in enumerate(pairs) if base == "kmeans")
        center = x[kmeans_index]
        bar_left = center - width / 2
        top = gap_base[kmeans_index]
        split = closed[kmeans_index]
        full_arrow = bar_left - 1.28
        remaining_arrow = bar_left - 0.13
        ax.set_xlim(x[0] - 3.08, x[-1] + 0.55)
        ax.hlines(top, full_arrow, bar_left, color="#555555", linestyle=":", linewidth=0.8)
        ax.hlines(split, remaining_arrow, bar_left, color="#555555", linestyle=":", linewidth=0.8)
        for xpos, bottom, label in (
            (full_arrow, 0.0, "k-means + silhouette"),
            (remaining_arrow, split, "k-means + DAMS"),
        ):
            ax.annotate(
                "", xy=(xpos, top), xytext=(xpos, bottom),
                arrowprops=dict(arrowstyle="<->", color="#222222", lw=1.2,
                                shrinkA=0, shrinkB=0),
            )
            ax.text(
                xpos - 0.09, (bottom + top) / 2,
                f"DAS improvement over\n{label}\n{top - bottom:.2f}%",
                ha="right", va="center", fontsize=9, color="#1a1a1a",
            )

    legend_handles = [
        Patch(
            facecolor=_LEGEND_GRAY,
            edgecolor="white",
            hatch="///",
            label="Recovered by DAMS",
        ),
        Patch(
            facecolor=_LEGEND_GRAY,
            edgecolor="white",
            label="Remaining advantage",
        ),
    ]
    if annotate_all:
        comparison_labels = (
            ("#1764CF", "-", "vs. comparator with the standard criterion"),
            ("#C53160", "--", "vs. comparator with DAMS"),
        )
        arrow_handles = [
            Line2D([], [], linestyle=linestyle, lw=1.5, color=color, label=label)
            for color, linestyle, label in comparison_labels
        ]
        for center, top, split in zip(x, gap_base, closed):
            for side, bottom, (color, linestyle, _) in zip((-1, 1), (0.0, split), comparison_labels):
                if not (np.isfinite(top) and np.isfinite(bottom)) or abs(top - bottom) < 1e-12:
                    continue
                edge = center + side * width / 2
                xpos = edge + side * 0.06
                ax.annotate(
                    "", xy=(xpos, top), xytext=(xpos, bottom),
                    arrowprops=dict(arrowstyle="<->", color=color, lw=1.5, linestyle=linestyle,
                                    shrinkA=0, shrinkB=0),
                )
                ax.hlines([bottom, top], min(edge, xpos), max(edge, xpos),
                          color=color, lw=0.6)
                ax.annotate(
                    f"{top - bottom:.2f}%", (xpos, (top + bottom) / 2),
                    xytext=(4 * side, 0), textcoords="offset points",
                    ha="right" if side < 0 else "left", va="center",
                    rotation=35 if abs(top - bottom) < 0.16 * span else 60,
                    fontsize=13, color=color, fontweight="bold",
                )
        for column, (handles, heading) in enumerate((
            (arrow_handles, "DAS improvement"),
            (legend_handles, "DAS advantage decomposition"),
        )):
            entries = handles
            if handles is arrow_handles and sample_size is not None:
                entries = [*handles, Line2D([], [], linestyle="none", label=f"N = {sample_size:,}")]
            legend = ax.legend(
                handles=entries, title=heading, loc="upper left",
                bbox_to_anchor=(0.035 + 0.54 * column, 0.98), frameon=False, borderaxespad=0,
                alignment="left", fontsize=11, title_fontsize=12,
                handlelength=2.3, labelspacing=0.35,
            )
            legend.get_title().set_fontweight("bold")
            if handles is arrow_handles:
                if sample_size is not None:
                    legend.get_texts()[-1].set_fontweight("bold")
                ax.add_artist(legend)
    else:
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.98),
            frameon=True,
            framealpha=0.92,
            edgecolor="#D0D0D0",
            fancybox=False,
            fontsize=10,
            borderpad=0.4,
            labelspacing=0.55,
            handletextpad=0.5,
            handlelength=2.3,
        )
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.55)
    sns.despine(ax=ax, top=True, right=True)
    if out_stem is not None:
        fig.tight_layout()
    if out_stem is not None:
        out = Path(f"{out_stem}.pdf")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Wrote {out}")
        plt.close(fig)


def plot_das_improvement_side_by_side(
    runs: list[dict],
    pairs: list[tuple[str, str]],
    *,
    eval_method: str,
    out_stem: Path,
    n_sims: int,
    trim_per_tail: int = 0,
) -> None:
    """Side-by-side: DAS improvement vs base vs vs DAMS, per family (appendix view)."""
    families = [pair_family(b) for b, _ in pairs]
    x = np.arange(len(pairs))
    width = 0.36

    base_means, dams_means, counts = [], [], []
    for base, dams in pairs:
        base_values, dams_values = _comparison_lifts(runs, base, dams, eval_method, trim_per_tail)
        bm, _, _, _ = mean_ci(base_values)
        dm, _, _, _ = mean_ci(dams_values)
        base_means.append(bm)
        dams_means.append(dm)
        counts.append(len(base_values))

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.bar(
        x - width / 2,
        base_means,
        width,
        color=[to_rgba(baseline_color(b)) for b, _ in pairs],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        dams_means,
        width,
        color=[to_rgba(baseline_color(d)) for _, d in pairs],
        edgecolor="white",
        linewidth=0.6,
        hatch="//",
    )
    ax.axhline(0.0, color="#C1121F", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(families, fontweight="bold", fontsize=11)
    ax.set_ylabel("DAS improvement ratio (%)", fontweight="bold", labelpad=8)
    title = _title_with_eval(
        "Ablation study: The incremental value of DAMS", eval_method
    )
    subtitle = f"Mean across {n_sims} runs"
    if trim_per_tail:
        subtitle = _run_count_subtitle(counts)
    subtitle += ";\nhigher = DAS better than comparator"
    ax.set_title(title, fontweight="bold", fontsize=13, pad=34)
    ax.text(
        0.5,
        1.02,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
        linespacing=1.25,
    )
    legend_handles = [
        Patch(
            facecolor=_LEGEND_GRAY,
            edgecolor="white",
            label="Segmentation +\nstandard model selection",
        ),
        Patch(
            facecolor=_LEGEND_GRAY,
            edgecolor="white",
            hatch="//",
            label="Segmentation + DAMS",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        framealpha=0.92,
        edgecolor="#D0D0D0",
        fancybox=False,
        fontsize=8.5,
        title="DAS improvement over",
        title_fontsize=9.5,
        borderpad=0.4,
        labelspacing=0.55,
        handletextpad=0.5,
        handlelength=1.8,
    )
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.55)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    for ext in ("pdf",):
        out = Path(f"{out_stem}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Wrote {out}")
    plt.close(fig)


def plot_das_improvement(
    runs: list[dict],
    pairs: list[tuple[str, str]],
    *,
    eval_method: str,
    dataset_target: str,
    out_stem: Path,
    n_sims: int,
    layout: str = "stacked",
    trim_per_tail: int = 0,
    gap_ci_level: int = 90,
    annotate_kmeans: bool = False,
    annotate_all: bool = False,
) -> None:
    del dataset_target  # kept for call-site compatibility
    if layout == "side_by_side":
        plot_das_improvement_side_by_side(
            runs, pairs, eval_method=eval_method, out_stem=out_stem, n_sims=n_sims,
            trim_per_tail=trim_per_tail,
        )
    elif layout == "stacked":
        plot_das_improvement_stacked(
            runs, pairs, eval_method=eval_method, out_stem=out_stem, n_sims=n_sims,
            trim_per_tail=trim_per_tail, gap_ci_level=gap_ci_level,
            annotate_kmeans=annotate_kmeans,
            annotate_all=annotate_all,
        )
    else:
        raise ValueError(f"Unknown layout={layout!r}; use 'stacked' or 'side_by_side'")


def print_summary(
    runs: list[dict], pairs: list[tuple[str, str]], methods: list[str],
    *, trim_per_tail: int = 0, gap_ci_level: int = 90,
) -> None:
    n = len(runs)
    print(f"\nDAS improvement ratio: Base vs +DAMS (n={n})")
    print("-" * 72)
    for base, dams in pairs:
        print(f"\n{pair_family(base)}")
        for method in methods:
            base_values, dams_values = _comparison_lifts(runs, base, dams, method, trim_per_tail)
            bm, blo, bhi, _ = mean_ci(base_values)
            dm, dlo, dhi, _ = mean_ci(dams_values)
            closed = bm - dm
            pct, pct_lo, pct_hi, paired_n = closed_proportion_ci(
                runs, base, dams, method, trim_per_tail=trim_per_tail, gap_ci_level=gap_ci_level
            )
            print(
                f"  {method:8s}  vs base={bm:+6.2f}% [{blo:+.2f},{bhi:+.2f}]  "
                f"vs DAMS={dm:+6.2f}% [{dlo:+.2f},{dhi:+.2f}]  "
                f"closed={closed:+.2f}pp ({format_pct(pct)}% of gap, "
                f"{gap_ci_level}% CI [{format_pct(pct_lo)}, {format_pct(pct_hi)}]%, "
                f"n={paired_n})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DAS improvement ratio vs base and vs DAMS comparators."
    )
    parser.add_argument(
        "pkl",
        type=str,
        nargs="?",
        default=None,
        help="Path to one main experiment .pkl (not *_stz.pkl)",
    )
    parser.add_argument(
        "--pkl",
        dest="pkl_opt",
        type=str,
        default=None,
        help="Same as positional pkl",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: same directory as the pkl)",
    )
    parser.add_argument("--min-sims", type=int, default=1)
    parser.add_argument(
        "--eval-methods",
        nargs="+",
        choices=("dr", "ipw", "dm", *STZ_EVAL_METHODS),
        default=list(EVAL_METHODS),
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="ablation_dams",
        help="Output stem prefix (default: ablation_dams)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        choices=("stacked", "side_by_side"),
        default="stacked",
        help="stacked = main-text gap decomposition; side_by_side = appendix view",
    )
    parser.add_argument(
        "--trim-per-tail", type=int, default=3,
        help="Drop this many paired runs from each tail of the per-run gap closed (default: %(default)s).",
    )
    parser.add_argument(
        "--gap-ci-level", type=int, default=90,
        help="Confidence level in percent for the paired bootstrap interval (default: 90).",
    )
    annotations = parser.add_mutually_exclusive_group()
    annotations.add_argument(
        "--annotate-kmeans", action="store_true",
        help="Label the full and remaining k-means gaps in the stacked plot.",
    )
    annotations.add_argument(
        "--annotate-all", action="store_true",
        help="Label the full and remaining gaps for all stacked bars.",
    )
    args = parser.parse_args()
    if args.trim_per_tail < 0:
        parser.error("--trim-per-tail must be nonnegative")
    if not 0 < args.gap_ci_level < 100:
        parser.error("--gap-ci-level must be between 0 and 100")

    pkl_arg = args.pkl_opt or args.pkl
    if not pkl_arg:
        raise SystemExit("error: pkl path required (positional or --pkl)")
    pkl_path = resolve_main_pkl(Path(pkl_arg))
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else pkl_path.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    runs, params = load_runs(pkl_path, min_sims=args.min_sims)
    methods = list(args.eval_methods)
    if any(m in STZ_EVAL_METHODS for m in methods):
        n_attached = attach_stz_sidecar(runs, pkl_path)
        print(f"Attached implementation data for {n_attached}/{len(runs)} runs")
    pairs = available_pairs(runs)
    if not pairs:
        raise SystemExit("No (base, *_dams) pairs found in results.")
    if args.annotate_kmeans and (args.layout != "stacked" or not any(base == "kmeans" for base, _ in pairs)):
        parser.error("--annotate-kmeans requires a stacked plot with a k-means pair.")
    if args.annotate_all and args.layout != "stacked":
        parser.error("--annotate-all requires the stacked layout.")

    dataset = str(params.get("dataset", "unknown")).replace("_", " ").title()
    target = str(params.get("target_col", "unknown")).replace("_", " ").title()
    dataset_target = f"{dataset} – {target}"
    n = len(runs)

    print(f"Loaded {n} runs from {pkl_path}")
    print_summary(runs, pairs, methods, trim_per_tail=args.trim_per_tail,
                  gap_ci_level=args.gap_ci_level)

    for method in methods:
        stem = out_dir / f"{args.prefix}_{method}"
        plot_das_improvement(
            runs,
            pairs,
            eval_method=method,
            dataset_target=dataset_target,
            out_stem=stem,
            n_sims=n,
            layout=args.layout,
            trim_per_tail=args.trim_per_tail,
            gap_ci_level=args.gap_ci_level,
            annotate_kmeans=args.annotate_kmeans,
            annotate_all=args.annotate_all,
        )


if __name__ == "__main__":
    main()
