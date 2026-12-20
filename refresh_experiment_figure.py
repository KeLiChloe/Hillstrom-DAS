"""Refresh figures from an experiment folder or a tree of experiment folders."""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from analysis import plot_algo_ranking as ranking
from analysis import plot_dams_vs_base as ablation
from analysis import plot_trend as trend


REPO_ROOT = Path(__file__).resolve().parent
SWEEP_PREFIXES = ("sample_frac_", "pilot_frac_", "treatment_cost_")
EXP_DEC_PANELS = (("dr", "AIPW"), ("stz", "STZ"), ("dual_dr", "Mixed"))


def experiment_folders(root: Path) -> dict[Path, list[Path]]:
    groups: dict[Path, list[Path]] = {}
    for path in sorted(root.rglob("*.pkl")):
        if (
            path.name.startswith(SWEEP_PREFIXES)
            and not path.stem.endswith("_stz")
            and not any(part.startswith(".") for part in path.relative_to(root).parts)
        ):
            groups.setdefault(path.parent, []).append(path)
    return groups


def rows_by_seed(rows: list[dict]) -> dict:
    indexed = {row["seed"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate seeds in checkpoint")
    return indexed


def snapshot_checkpoint(path: Path, snapshot: Path) -> None:
    """Copy a main/sidecar pair and retry if a checkpoint is being written."""
    sidecar = path.with_stem(path.stem + "_stz")
    files = [path, sidecar] if sidecar.is_file() else [path]
    for attempt in range(5):
        try:
            for file in files:
                shutil.copyfile(file, snapshot / file.name)
            main = trend._pkl_load(snapshot / path.name)
            if len(files) == 2:
                side = trend._pkl_load(snapshot / sidecar.name)
                main_seeds = rows_by_seed(main["results"]).keys()
                side_seeds = rows_by_seed(side["results"]).keys()
                if not main_seeds <= side_seeds:
                    raise ValueError("STZ checkpoint is missing seeds from the main checkpoint")
            return
        except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            if attempt == 4:
                raise RuntimeError(f"Could not read a consistent snapshot of {path}: {exc}") from exc
            sleep(0.3)


def attach_logistic_comparators(experiments: list[dict], reference_root: Path) -> None:
    """Reuse historical comparator policies on the logistic experiment's evaluation data."""
    for exp in experiments:
        params = exp["params"]
        reference = (
            reference_root / params["dataset"] / params["target_col"]
            / params["mu_model_type"] / exp["path"].parent.name / exp["path"].name
        )
        source = trend._pkl_load(reference)
        side = trend._pkl_load(reference.with_stem(reference.stem + "_stz"))
        source_rows = rows_by_seed(source["results"])
        source_impl = rows_by_seed(side["results"])
        cost = float(params.get("treatment_cost", 0))
        if cost != 0 or float(source["params"].get("treatment_cost", 0)) != 0:
            raise ValueError("Historical sample sweep backfill requires zero treatment cost")
        paired, skipped = [], []
        for row in exp["results"]:
            seed = row["seed"]
            current = row.get("implementation")
            past = source_impl.get(seed, {}).get("implementation")
            if seed not in source_rows or current is None or past is None or not all(
                np.array_equal(current[k], past[k]) for k in ("customer_id", "D", "y")
            ):
                skipped.append(seed)
                continue
            for algo in trend.REQUESTED_BASELINES:
                if algo in row or algo not in source_rows[seed] or algo not in past["actions"]:
                    continue
                actions = past["actions"][algo]
                current["actions"][algo] = actions
                dm = float(np.mean(current["mu_impl"][np.arange(len(actions)), actions], dtype=np.float64))
                row[algo] = {
                    "dm": dm,
                    **{
                        metric: trend.compute_net_ope_value(row, algo, f"{metric}_net", 0)
                        for metric in ("dr", "dual_dr", "ipw")
                    },
                }
                if not all(np.isfinite(value) for value in row[algo].values()):
                    raise ValueError(f"Cannot evaluate {algo} for seed {seed} in {exp['path'].name}")
            paired.append(row)
        print(f"{exp['path'].name}: {len(paired)}/{len(exp['results'])} paired with exp_nov")
        if skipped:
            print(f"  Skipped seeds: {', '.join(map(str, skipped))}")
        exp["results"] = paired
        exp["n_sims"] = len(paired)


def refresh_ablation(paths: list[Path], figures: Path, min_sims: int) -> None:
    experiments = []
    for path in paths:
        runs, params = ablation.load_runs(path, min_sims=min_sims)
        pairs = ablation.available_pairs(runs)
        if not pairs:
            raise ValueError(f"No standard/DAMS comparator pairs in {path.name}")
        methods = list(ablation.EVAL_METHODS)
        if path.with_stem(path.stem + "_stz").is_file():
            ablation.attach_stz_sidecar(runs, path)
            methods.extend(ablation.STZ_EVAL_METHODS)
        prefix = "ablation_dams" if len(paths) == 1 else f"ablation_dams_{path.stem}"
        panels = [(key, title) for key, title in trend.EVAL_PANELS if key in methods]
        ablation.configure_plot_style()
        fig, axes = plt.subplots(2, 3, figsize=(21.9, 11))
        fig.suptitle("How Much of the DAS Advantage Does DAMS Recover?", fontweight="bold")
        for ax, letter, (method, title) in zip(axes.flat, "abcdef", panels):
            ablation.plot_das_improvement_stacked(
                runs, pairs, eval_method=method, out_stem=None,
                n_sims=len(runs), annotate_all=True, trim_per_tail=0, gap_ci_level=95,
                ax=ax, panel_title=f"({letter}) {title}",
            )
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        trend._save_fig(fig, figures, f"{prefix}_panels")
        experiments.append({"params": params, "results": runs, "x_value": params["sample_frac"]})
    ranking.plot_conversion_ranks(experiments, figures / "estimated_conversion_rank.pdf", "sample_frac")


def uses_exp_dec_rankings(folder: Path, sweep_kind: str) -> bool:
    return "exp_dec" in folder.parts and sweep_kind == "sample_frac"


def refresh_sweep(
    folder: Path, snapshot: Path, figures: Path, reference_root: Path, min_sims: int
) -> None:
    trend.configure_plot_style()
    kind = trend.detect_sweep_kind(snapshot)
    experiments, incomplete = trend.load_experiment_pkls(snapshot, min_sims, kind)
    trend.print_incomplete_pkl_warning(incomplete, experiments, min_sims)
    has_impl = trend._ensure_implementation_data(experiments)
    if (
        kind == "sample_frac"
        and not experiments[0]["params"].get("data_split")
        and "exp_nov_action_logistic" in folder.parts
        and any(part.startswith("meta_mu_") for part in folder.parts)
    ):
        attach_logistic_comparators(experiments, reference_root)
        experiments = [exp for exp in experiments if exp["n_sims"] >= min_sims]
        if not experiments:
            raise ValueError("No sample points meet the minimum after seed pairing")
    params, sweep = trend.assert_consistent_experiment_meta(experiments, kind)
    title = trend.sweep_display_title(experiments) if params.get("data_split") else None
    if title:
        print(f"[SWEEP] {title}")
        for exp in experiments:
            p = exp["params"]
            print(f"  {exp['path'].name}: N={exp['n_cohort']:,}, saved {exp['n_sims']}/{p.get('N_sim', '?')}")
    exp_dec_rankings = uses_exp_dec_rankings(folder, kind)
    ranking.plot_conversion_ranks(
        experiments, figures / "estimated_conversion_rank.pdf", kind, experiment_title=title,
        aipw_only=exp_dec_rankings,
    )
    if kind == "sample_frac":
        ranking.plot_experiment_rankings(
            experiments, figures / "mean_rank_sample_frac", experiment_title=title,
            method_specs=ranking.EXP_DEC_METHOD_SPECS if exp_dec_rankings else ranking.METHOD_SPECS,
        )
    panels = EXP_DEC_PANELS if exp_dec_rankings else trend.EVAL_PANELS
    for ref, baselines, title in trend.das_comparisons(experiments):
        if exp_dec_rankings:
            baselines = [
                algo for algo in baselines
                if algo != trend.DAST_ALGO and algo not in trend.DAS_ACTIONS
                and not algo.startswith("uniform_")
            ]
        if baselines:
            refresh_comparison(experiments, sweep, figures, ref, baselines, title, has_impl, panels=panels)


def refresh_comparison(experiments, sweep, figures, ref, comparators, title, has_impl, *, panels):
    kind = sweep.kind
    params = experiments[0]["params"]
    slug = trend.comparison_slug(params, ref)
    settings = dict(
        sweep=sweep, plot_title=title, slug=slug, das_algo=ref,
        n_sims=int(params.get("N_sim", 100)), fig_dir=figures, filter_outliers=False,
        outlier_method="nstd", n_std=3, iqr_k=1.5,
    )
    if kind == "treatment_cost":
        trend._run_treatment_cost_plots(experiments, comparators, **settings)
        return
    methods = {method for method, _ in panels}
    summaries = trend._run_improvement_plots(
        experiments, comparators, **settings, separate_figures=False,
        eval_methods=[method for method in trend.DEFAULT_EVAL_METHODS if method in methods],
    )
    if has_impl:
        summaries.update(trend._run_advantage_plots(
            experiments, comparators, **settings, separate_figures=False,
            stz_variants=tuple((key, fn) for key, fn in trend.STZ_VARIANTS if key in methods),
        ))
    trend.plot_evaluation_panels(
        summaries, sweep=sweep, plot_title=title, fig_dir=figures,
        out_stem=f"{kind}_{settings['slug']}_panels", panels=panels,
        vertical=panels == EXP_DEC_PANELS,
    )


def remove_replaced_variant_outputs(destination: Path, published: list[Path]) -> None:
    """Remove only old generated files with newly published replacements."""
    folders = set()
    for panel in published:
        if not panel.name.endswith("_panels.pdf"):
            continue
        for variant in trend.DAS_ACTIONS:
            suffix = f"_{variant}_"
            if suffix not in panel.name:
                continue
            old_root = destination / variant
            old_dir = old_root / panel.parent.relative_to(destination)
            old_panel = old_dir / panel.name.replace(suffix, "_", 1)
            if old_panel.is_file() and old_panel.resolve() == old_panel:
                old_panel.unlink()
                if panel.with_name("plot_data.csv") in published:
                    (old_dir / "plot_data.csv").unlink(missing_ok=True)
                folders.update((old_dir, old_root))
    for folder in sorted(folders, key=lambda p: -len(p.parts)):
        if folder.is_dir() and not folder.is_symlink() and not any(folder.iterdir()):
            folder.rmdir()


def refresh_folder(
    folder: Path, paths: list[Path], destination: Path, reference_root: Path, min_sims: int
) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".refresh-") as temp:
        stage = Path(temp)
        snapshot = stage / "input" / folder.name
        figures = stage / "figures"
        snapshot.mkdir(parents=True)
        figures.mkdir()
        for path in paths:
            snapshot_checkpoint(path, snapshot)
        if "ablation" in folder.parts:
            refresh_ablation([snapshot / path.name for path in paths], figures, min_sims)
        else:
            refresh_sweep(folder, snapshot, figures, reference_root, min_sims)
        outputs = [path for path in figures.rglob("*") if path.suffix in {".pdf", ".csv"}]
        if not any(path.suffix == ".pdf" for path in outputs):
            raise ValueError("No figures were generated")
        published = []
        for path in outputs:
            output = destination / path.relative_to(figures)
            output.parent.mkdir(parents=True, exist_ok=True)
            path.replace(output)
            published.append(output)
            if output.name.endswith("_panels.pdf"):
                trend.remove_single_evaluation_figures(output)
        remove_replaced_variant_outputs(destination, published)
    return len(outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment group or directory containing multiple groups")
    parser.add_argument("--reference-root", type=Path, default=REPO_ROOT / "exp_nov",
                        help="Historical results for the logistic sample sweeps")
    parser.add_argument("--output-root", type=Path, help="Write figures to a separate directory tree")
    parser.add_argument("--min-sims", type=int, default=1, help="Minimum saved simulations per point")
    parser.add_argument("--dry-run", action="store_true", help="List groups without redrawing")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir() or args.min_sims < 1:
        parser.error("ROOT must be a directory and --min-sims must be positive")
    groups = experiment_folders(root)
    if not groups:
        parser.error(f"No sample, pilot, or treatment-cost checkpoints in {root}")
    reference = args.reference_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve() if args.output_root else root
    failures = []
    for folder, paths in groups.items():
        print(f"[GROUP] {folder} ({len(paths)} checkpoints)", flush=True)
        if args.dry_run:
            continue
        try:
            count = refresh_folder(folder, paths, output_root / folder.relative_to(root), reference, args.min_sims)
            print(f"[OK] Updated {count} files")
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, KeyError) as exc:
            failures.append(folder)
            print(f"[ERROR] {folder}: {exc}", file=sys.stderr, flush=True)
    if failures:
        print(f"{len(failures)} of {len(groups)} groups failed", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
