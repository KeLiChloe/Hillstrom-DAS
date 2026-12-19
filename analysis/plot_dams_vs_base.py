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
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

_ANALYSIS_DIR = Path(__file__).resolve().parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

from plot_style import baseline_color, baseline_label, to_rgba  # noqa: E402
from stz import STZ_VR, STZ_basic  # noqa: E402

DAST_ALGO = "dast"

PAIRS = (
    ("kmeans", "kmeans_dams"),
    ("gmm", "gmm_dams"),
    ("clr", "clr_dams"),
)

EVAL_METHODS = ("dual_dr", "dr", "ipw", "dm")
STZ_EVAL_METHODS = {
    "stz": STZ_basic,
    "stz_vr": STZ_VR,
}
EVAL_TITLES = {
    "dual_dr": "",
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


def das_improvement_ratio(vt: float, vb: float) -> float:
    """Same definition as analysis/plot_trend.py."""
    if not np.isfinite(vt) or not np.isfinite(vb) or abs(vb) < 1e-12:
        return float("nan")
    return float((vt - vb) / vb * 100.0)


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
    return [(b, d) for b, d in PAIRS if b in keys and d in keys]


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
    if trim_per_tail:
        n = len(base_values)
        if n <= 2 * trim_per_tail:
            raise ValueError(f"{base}/{eval_method}: cannot trim {trim_per_tail} from each tail of {n} paired runs")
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


def _trim_subtitle(counts, trim_per_tail):
    lo, hi = min(counts), max(counts)
    count_text = str(lo) if lo == hi else f"{lo}–{hi}"
    return f"{count_text} runs per method ({trim_per_tail} trimmed per tail)"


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
    # Stack always sums to gap_vs_standard: bottom=closed by DAMS, top=remaining.
    remaining = np.clip(gap_dams, 0.0, None)
    closed = gap_base - remaining
    worse = closed < 0  # DAMS widens the gap (rare): show full bar as remaining
    closed = np.where(worse, 0.0, closed)
    remaining = np.where(worse, gap_base, remaining)
    return families, gap_base, remaining, closed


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
        figsize = (7.3, 5.5) if annotate_all else (8.0, 4.0) if annotate_kmeans else (4.4, 4.0)
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.figure
    closed_colors = [
        (*to_rgba(baseline_color(d))[:3], 0.40) for _, d in pairs
    ]
    remain_colors = [to_rgba(baseline_color(b)) for b, _ in pairs]

    ax.bar(
        x,
        closed,
        width,
        color=closed_colors,
        edgecolor="white",
        linewidth=0.6,
        hatch="///",
    )
    ax.bar(
        x,
        remaining,
        width,
        bottom=closed,
        color=remain_colors,
        edgecolor="white",
        linewidth=0.6,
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
    ax.set_title(panel_title or title, loc="center", fontweight="bold",
                 fontsize=20 if annotate_all else 12, pad=9)

    # Percent-of-gap closed labels on the bottom segment when it is tall enough.
    ymax = float(np.nanmax(gap_base)) if len(gap_base) else 1.0
    ax.set_ylim(0.0, max(20.0, ymax * (1.29 if annotate_all else 1.05) if np.isfinite(ymax) else 20.0))
    for xi, c, g, (pct, pct_lo, pct_hi, _) in zip(x, closed, gap_base, intervals):
        if not np.isfinite(c) or not np.isfinite(g) or g <= 1e-9 or c <= 0:
            continue
        if c < 0.08 * max(ymax, 1.0):
            continue
        interval = f"[{format_pct(pct_lo)}, {format_pct(pct_hi)}]%"
        label = (
            f"{format_pct(pct)}% {interval}\nrecovered"
            if annotate_all else f"{format_pct(pct)}% recovered\n{interval}"
        )
        ax.text(
            xi,
            c / 2.0,
            label,
            ha="center",
            va="center",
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
                if not np.isfinite(top) or top <= bottom:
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
                    rotation=60,
                    fontsize=13, color=color, fontweight="bold",
                )
        legends = []
        for handles, heading in (
            (arrow_handles, "DAS improvement"),
            (legend_handles, "DAS advantage decomposition"),
        ):
            legend = ax.legend(
                handles=handles, title=heading, loc="upper left",
                bbox_to_anchor=(0.5, 0.99), frameon=False, borderaxespad=0,
                alignment="left", fontsize=14, title_fontsize=15,
                handlelength=2.3, labelspacing=0.35,
            )
            legend.get_title().set_fontweight("bold")
            legends.append(legend)
            if handles is arrow_handles:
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
    if annotate_all:
        top = 0.96
        for legend in legends:
            height = legend.get_window_extent().height / ax.bbox.height
            legend.set_bbox_to_anchor((0.035, top), transform=ax.transAxes)
            top -= height + 0.035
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
        subtitle = _trim_subtitle(counts, trim_per_tail)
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
