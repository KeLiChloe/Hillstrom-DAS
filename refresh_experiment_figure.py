"""Refresh figures from an experiment folder or a tree of experiment folders."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep


os.environ.setdefault("MPLBACKEND", "Agg")

from analysis.plot_style import EVALUATION_METHODS

REPO_ROOT = Path(__file__).resolve().parent
SWEEP_PREFIXES = ("sample_frac_", "pilot_frac_", "treatment_cost_")
# Older runs used the unsuffixed key for the 100-tree benchmark.
OMITTED_CAUSAL_FORESTS = ("causal_forest", "causal_forest_100")
REFRESH_STATE = ".refresh-figures.json"


def experiment_folders(root: Path, *, include_all: bool = False) -> dict[Path, list[Path]]:
    groups: dict[Path, list[Path]] = {}
    for path in sorted(root.rglob("*.pkl")):
        if (
            path.name.startswith(SWEEP_PREFIXES)
            and (include_all or path.stem != "sample_frac_all")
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


def exclude_small_causal_forests(rows: list[dict]) -> None:
    """Drop the 100-tree scores and actions from the plotting snapshot."""
    for row in rows:
        implementation = row.get("implementation") or {}
        actions = implementation.get("actions") or {}
        for algo in OMITTED_CAUSAL_FORESTS:
            row.pop(algo, None)
            actions.pop(algo, None)


def exclude_dams_variants(rows: list[dict]) -> None:
    for row in rows:
        actions = (row.get("implementation") or {}).get("actions") or {}
        for records in (row, actions):
            for name in tuple(records):
                if name.endswith(("-dams", "_dams")):
                    del records[name]


def snapshot_checkpoint(path: Path, snapshot: Path) -> dict:
    """Copy a main/sidecar pair and retry if a checkpoint is being written."""
    from analysis import plot_trend as trend

    sidecar = path.with_stem(path.stem + "_stz")
    files = [path, sidecar] if sidecar.is_file() else [path]
    for attempt in range(5):
        try:
            for file in files:
                shutil.copyfile(file, snapshot / file.name)
            main_path = snapshot / path.name
            main = trend._pkl_load(main_path)
            loaded = {main_path: main}
            if len(files) == 2:
                side_path = snapshot / sidecar.name
                side = trend._pkl_load(side_path)
                main_seeds = rows_by_seed(main["results"]).keys()
                side_seeds = rows_by_seed(side["results"]).keys()
                if not main_seeds <= side_seeds:
                    raise ValueError("STZ checkpoint is missing seeds from the main checkpoint")
                loaded[side_path] = side
            return loaded
        except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            if attempt == 4:
                raise RuntimeError(f"Could not read a consistent snapshot of {path}: {exc}") from exc
            sleep(0.3)


def add_group_results(path: Path, main: dict) -> int:
    """Read finished algorithm groups into the plotting snapshot, keyed by seed."""
    from analysis import plot_trend as trend

    params = main["params"]
    token = params.get("group_cache_id")
    groups = params.get("algorithm_groups")
    if not token or not groups or len(main["results"]) >= params["N_sim"]:
        return 0
    cache = path.parent / f".{path.stem}.{token}.groups"
    available = {part.name for part in cache.glob("*.part")}
    if not available:
        return 0
    allowed = set(params["ALGO_LIST"])
    published = rows_by_seed(main["results"])
    partial_rows = []
    for seed in params.get("seed_plan", ()):
        if seed in published:
            continue
        row, actions = {"seed": seed}, {}
        for i, group in enumerate(groups):
            name = f"{seed}.{i}.part"
            if name not in available:
                continue
            try:
                result, group_actions = trend._pkl_load(cache / name)
            except FileNotFoundError:
                continue
            expected = (set(group) - {"uniform"}) & allowed
            if "uniform" in group:
                expected.update(a for a in allowed if a.startswith("uniform_"))
            if result["seed"] != seed or set(result) - {"seed"} != expected or set(group_actions) - expected:
                raise ValueError(f"Unexpected seed or algorithms in {cache / name}")
            row.update(result)
            actions.update(group_actions)
        if len(row) == 1:
            continue
        if actions:
            try:
                _, offline, _ = trend._pkl_load(cache / f"{seed}.inputs")
            except FileNotFoundError:
                # Publication can remove temporary files while a refresh is in progress.
                continue
            attach_group_actions(row, actions, offline, params)
        row["_partial_group_result"] = True
        partial_rows.append(row)
    main["results"].extend(partial_rows)
    main["partial_group_results"] = len(partial_rows)
    return len(partial_rows)


def attach_group_actions(row, actions, offline, params):
    import numpy as np

    from action_encoding import actions_match_ipw
    from data_utils import verify_impl_customer_alignment

    if offline["cohort_size"] != params["cohort_size"]:
        raise ValueError(f"Group inputs have a different cohort size for seed {row['seed']}")
    customer_id = offline["impl_customer_id"]
    D = np.asarray(offline["D_impl"], dtype=np.int8)
    y = np.asarray(offline["y_impl"], dtype=np.float32)
    verify_impl_customer_alignment(customer_id, D, y, offline["D_cohort"], offline["y_cohort"])
    for algo, action in actions.items():
        if not actions_match_ipw(D, y, action, float(row[algo]["ipw"])):
            raise ValueError(f"{algo} actions do not reproduce stored IPW for seed {row['seed']}")
    row["implementation"] = {
        "customer_id": customer_id, "D": D, "y": y,
        "actions": {algo: np.asarray(action, dtype=np.int8) for algo, action in actions.items()},
        "cohort_size": offline["cohort_size"], "n_impl": len(D),
        "Gamma": offline.get("gamma_impl"), "mu_impl": offline.get("mu_impl"),
    }


def attach_logistic_comparators(experiments: list[dict], reference_root: Path) -> None:
    """Reuse historical comparator policies on the logistic experiment's evaluation data."""
    import numpy as np

    from analysis import plot_trend as trend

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
                if algo in OMITTED_CAUSAL_FORESTS:
                    continue
                if algo in row or algo not in source_rows[seed] or algo not in past["actions"]:
                    continue
                actions = past["actions"][algo]
                current["actions"][algo] = actions
                dm = float(np.mean(current["mu_impl"][np.arange(len(actions)), actions], dtype=np.float64))
                row[algo] = {
                    "dm": dm,
                    **{
                        metric: trend.compute_net_ope_value(row, algo, f"{metric}_net", 0)
                        for metric in ("dr", "ipw")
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


def refresh_ablation(paths: list[Path], figures: Path, min_sims: int, *, remove_extreme: int = 0) -> None:
    from analysis import plot_algo_ranking as ranking
    from analysis import plot_dams_vs_base as ablation
    from analysis import plot_trend as trend

    experiments = []
    for path in paths:
        runs, params = ablation.load_runs(path, min_sims=min_sims)
        if path.with_stem(path.stem + "_stz").is_file():
            ablation.attach_stz_sidecar(runs, path)
        exclude_small_causal_forests(runs)
        size = trend.resolve_cohort_size(path, params)
        experiments.append({"params": params, "results": runs, "x_value": params["sample_frac"],
                            "n_cohort": size})
    plot_sample_size_dams_ablation(experiments, figures, min_sims, remove_extreme)
    for exp in experiments:
        exclude_dams_variants(exp["results"])
    ranking.plot_outcome_rate_ranks(
        experiments, figures, "sample_frac", trim_per_tail=remove_extreme,
        method_specs=EVALUATION_METHODS,
    )


def plot_sample_size_dams_ablation(experiments, figures: Path, min_sims: int, remove_extreme: int,
                                   *, average_methods=False, smallest_first=False) -> None:
    from analysis import plot_dams_vs_base as ablation
    from analysis import plot_trend as trend

    keys = {key for exp in experiments for row in exp["results"] for key in row}
    references = [ref for ref in trend.DAS_ACTIONS if ref in keys]
    if not references and ablation.DAST_ALGO in keys:
        references = [ablation.DAST_ALGO]

    methods = dict(EVALUATION_METHODS) if average_methods else {"dr": "AIPW"}
    suffix = "mean" if average_methods else "dr"
    ablation.configure_plot_style()
    ordered = sorted(experiments, key=lambda exp: exp["n_cohort"], reverse=not smallest_first)
    for ref in references:
        for exp in ordered:
            rows = exp["results"]
            summary = ablation.mean_gap_summary(
                rows, ablation.available_pairs(rows), ref, methods=methods,
                min_sims=min_sims, trim_per_tail=remove_extreme,
            )
            if summary:
                ref_label = "DAS" if ref == ablation.DAST_ALGO else trend.baseline_label(ref)
                ablation.plot_gap_decomposition(
                    [(exp["n_cohort"], summary)], ref_label, figures / f"ablation_dams_{ref}_arrows_{suffix}.pdf",
                    params=exp["params"], method_labels=list(methods.values()),
                )
                break


def dams_generalization_dir(destination: Path) -> Path:
    for root in destination.parents:
        if root.name == "exp_jan_scale":
            relative = destination.relative_to(root)
            if "ablation" not in relative.parts:
                return root / "ablation" / "dams_generalization" / relative
            break
    return destination


def remove_replaced_sample_ablation_outputs(destination, published):
    for path in published:
        if path.parent == destination and path.name.startswith("ablation_dams_dast") and path.name.endswith("_arrows_mean.pdf"):
            stem = path.name.removesuffix("_mean.pdf")
            for method in ("dr", "dual_dr"):
                path.with_name(f"{stem}_{method}.pdf").unlink(missing_ok=True)
    replacements = [path for path in published if path.parent == destination
                    and path.name.startswith("ablation_dams_dast") and path.name.endswith("_arrows_dr.pdf")]
    if replacements:
        for path in replacements:
            path.with_name(path.name.removesuffix("_arrows_dr.pdf") + "_arrows_dual_dr.pdf").unlink(missing_ok=True)
        for method in ("dr", "dual_dr"):
            for old in destination.glob(f"ablation_dams_sample_frac_*_arrows_{method}.pdf"):
                old.unlink(missing_ok=True)


def attach_meta_das_reference(folder: Path, experiments: list[dict], reference_root: Path) -> list[dict]:
    """Supply historical DAS scores to meta-only checkpoints for the summary."""
    from analysis import plot_trend as trend

    if "exp_nov_meta" not in folder.parts:
        return experiments
    if any("dast" in row for exp in experiments for row in exp["results"]):
        return experiments
    paired = []
    for exp in experiments:
        params = exp["params"]
        path = (reference_root / params["dataset"] / params["target_col"]
                / params["mu_model_type"] / folder.name / exp["path"].name)
        if not path.is_file():
            return experiments
        reference = trend._pkl_load(path)
        keys = (
            "dataset", "target_col", "sample_frac", "pilot_frac", "train_frac", "mu_model_type",
            "treatment_cost", "data_split", "treatment_action_order", "criteo_source",
        )
        if any(params.get(key) != reference["params"].get(key) for key in keys):
            raise ValueError(f"{path}: DAS reference does not match the meta-learner evaluation settings")
        das_by_seed = {
            seed: row["dast"] for seed, row in rows_by_seed(reference["results"]).items() if "dast" in row
        }
        runs = [{**row, "dast": das_by_seed[seed]} for seed, row in rows_by_seed(exp["results"]).items()
                if seed in das_by_seed]
        print(f"{exp['path'].name}: {len(runs)}/{exp['n_sims']} paired with historical DAS")
        paired.append({**exp, "results": runs, "n_sims": len(runs)})
    return paired


def zero_cost_sources(folder: Path) -> list[Path]:
    """Resolve the matching sample sweep, including cross-fit suffixes."""
    if folder.parts[-4:-2] not in {("criteo", "conversion"), ("hillstrom", "conversion"), ("lazada", "response")}:
        return []
    match = re.fullmatch(r"treatment_cost_with_fixed_([0-9.]+)_sample_frac_([0-9.]+)_pilot_frac(.*)", folder.name)
    if not match:
        return []
    fraction, pilot, suffix = match.groups()
    pct = round(float(fraction) * 100, 1)
    tag = f"{int(pct):03d}" if pct.is_integer() else f"{pct:05.1f}"
    model = folder.parent.with_name(folder.parent.name + suffix)
    sample = model / f"sample_frac_with_fixed_{pilot}_pilot_frac" / f"sample_frac_{tag}.pkl"
    if folder.parts[-4] == "criteo":
        return [sample]
    return [sample, folder / "zero_logistic.pkl"]


def load_zero_source(path, snapshot):
    from analysis import plot_trend as trend

    pair = snapshot_checkpoint(path, snapshot)
    main_path = snapshot / path.name
    main = pair[main_path]
    if path.name.startswith("sample_frac_"):
        add_group_results(path, main)
    trend.merge_stz_sidecars([{**main, "path": main_path}], load_pkl=pair.__getitem__)
    return main


def attach_zero_cost(experiments, sample, logistic, min_sims):
    """Combine zero-cost policies only in memory, on the same customers and seeds."""
    import numpy as np

    ref = experiments[0]["params"]
    keys = (
        "dataset", "target_col", "data_split", "cohort_size", "sample_frac", "pilot_frac",
        "train_frac", "mu_model_type", "mu_preprocessing", "ope_mu_hparams", "mu_crossfit_folds",
        "seed_sequence", "criteo_source", "criteo_csv_path", "training_only_scaling",
        "value_type", "min_leaf_size", "M_candidates", "n_folds_dams", "dams_mu_protocol",
        "dams_inner_crossfit_folds", "dams_tie_break", "split_tie_break", "lightgbm_clf_scale_pos_weight",
    )
    log_key = "dast-logistic-action"
    algos = ref["ALGO_LIST"]
    needs_extra = logistic is not None
    for source in [sample, *([logistic] if needs_extra else []), *experiments]:
        params = source["params"]
        if (source is sample or source is logistic) and params["treatment_cost"] != 0:
            raise ValueError("Expected zero treatment cost in the baseline checkpoints")
        fields = keys if source is sample and (needs_extra or log_key not in algos) else (*keys, "logistic_action_c", "logistic_min_per_arm_class")
        for key in fields:
            if params.get(key) != ref.get(key):
                raise ValueError(f"Cannot pair zero cost: inconsistent {key}")
        required = ([a for a in algos if a != log_key] if source is sample and needs_extra
                    else [log_key] if source is logistic else algos)
        for algo in required:
            if (algo not in params["ALGO_LIST"] or
                    params.get("dast_action_methods", {}).get(algo) != ref.get("dast_action_methods", {}).get(algo)):
                raise ValueError(f"Cannot pair zero cost: missing or inconsistent {algo}")

    base = rows_by_seed(sample["results"])
    extra = rows_by_seed(logistic["results"]) if needs_extra else base
    levels = [rows_by_seed(exp["results"]) for exp in experiments]
    common = set.intersection(set(base), set(extra), *(set(level) for level in levels))
    rows = []
    for seed in sorted(common):
        a, b = base[seed], extra[seed]
        policies = {k: b if k == log_key else a for k in algos}
        if a.get("_partial_group_result") and any(k not in row for k, row in policies.items()):
            continue
        impl = a["implementation"]
        if a.get("_partial_group_result"):
            # Published sidecars sort customers, while worker shards retain split order.
            order = np.argsort(impl["customer_id"], kind="stable")
            impl = {**impl, **{key: np.asarray(impl[key])[order]
                              for key in ("customer_id", "D", "y", "mu_impl", "Gamma")
                              if impl.get(key) is not None},
                    "actions": {k: np.asarray(v)[order] for k, v in impl["actions"].items()}}
        for other in [*([b] if needs_extra else []), *(level[seed] for level in levels)]:
            for field in ("customer_id", "D", "y"):
                if not np.array_equal(impl[field], other["implementation"][field]):
                    raise ValueError(f"Cannot pair zero cost: {field} differs for seed {seed}")
        actions = {k: impl["actions"][k] for k in algos if not needs_extra or k != log_key}
        if needs_extra:
            actions[log_key] = b["implementation"]["actions"][log_key]
        rows.append({"seed": seed, "implementation": {**impl, "actions": actions},
                     **{k: row[k] for k, row in policies.items()}})
    if len(rows) < min_sims:
        print(f"[SKIP] Zero cost: only {len(rows)} paired seeds (need {min_sims})")
        return
    for exp, level in zip(experiments, levels):
        exp["results"] = [level[row["seed"]] for row in rows]
        exp["n_sims"] = len(rows)
    experiments.insert(0, {**experiments[0], "params": {**ref, "treatment_cost": 0.0},
                           "results": rows, "x_value": 0.0, "x_plot": 0.0})
    print(f"[ZERO] Reused sample_frac on {len(rows)} shared seeds across costs")


def refresh_sweep(
    folder: Path, snapshot: Path, figures: Path, reference_root: Path, min_sims: int,
    *, load_pkl, mean_improvement_only: bool = False, remove_extreme: int = 0,
) -> None:
    from analysis import plot_trend as trend

    trend.configure_plot_style()
    kind = trend.detect_sweep_kind(snapshot)
    experiments, incomplete = trend.load_experiment_pkls(snapshot, min_sims, kind, load_pkl=load_pkl)
    trend.print_incomplete_pkl_warning(incomplete, experiments, min_sims)
    needs_backfill = (
        kind == "sample_frac"
        and not experiments[0]["params"].get("data_split")
        and "exp_nov_action_logistic" in folder.parts
        and any(part.startswith("meta_mu_") for part in folder.parts)
    )
    has_impl = trend._ensure_implementation_data(experiments, load_pkl=load_pkl)
    if needs_backfill:
        attach_logistic_comparators(experiments, reference_root)
        experiments = [exp for exp in experiments if exp["n_sims"] >= min_sims]
        if not experiments:
            raise ValueError("No sample points meet the minimum after seed pairing")
    for exp in experiments:
        exclude_small_causal_forests(exp["results"])
    if kind == "sample_frac" and not mean_improvement_only:
        generalization = dams_generalization_dir(folder) != folder
        plot_sample_size_dams_ablation(
            experiments, figures, min_sims, remove_extreme,
            average_methods=generalization, smallest_first=generalization,
        )
        trend.configure_plot_style()
    for exp in experiments:
        exclude_dams_variants(exp["results"])
    params, sweep = trend.assert_consistent_experiment_meta(experiments, kind)
    title = trend.sweep_display_title(experiments) if params.get("data_split") else None
    partial = any(exp.get("partial_group_results") for exp in experiments)
    if partial:
        title = f"{title or trend.experiment_display_title(params)} · Partial results"
    if title:
        print(f"[SWEEP] {title}")
        for exp in experiments:
            p = exp["params"]
            print(f"  {exp['path'].name}: N={exp['n_cohort']:,}, "
                  f"{exp['n_sims'] - exp.get('partial_group_results', 0)}/{p.get('N_sim', '?')} fully paired")
            if partial:
                counts = {algo: sum(algo in row for row in exp["results"])
                          for algo in p["ALGO_LIST"] if algo not in OMITTED_CAUSAL_FORESTS}
                print("    " + ", ".join(f"{algo} {count}" for algo, count in counts.items()))

    if trend.is_uniform_cost_sweep(kind, params):
        if not mean_improvement_only:
            sources = zero_cost_sources(folder)
            if sources and all(exp["params"]["treatment_cost"] > 0 for exp in experiments):
                if sources[0].is_file():
                    sample = load_zero_source(sources[0], snapshot)
                    missing = set(params["ALGO_LIST"]) - set(sample["params"]["ALGO_LIST"])
                    if not missing:
                        attach_zero_cost(experiments, sample, None, min_sims)
                    elif len(sources) > 1 and missing == {"dast-logistic-action"} and sources[1].is_file():
                        logistic = load_zero_source(sources[1], snapshot)
                        attach_zero_cost(experiments, sample, logistic, min_sims)
                    else:
                        print(f"[SKIP] Zero cost: missing {sorted(missing)}")
                else:
                    print(f"[SKIP] Zero cost: waiting for {sources[0]}")
            trend.plot_cost_policy_values(experiments, figures, remove_extreme)
        return

    def improvement_comparisons(points):
        for ref, baselines, comparison_title in trend.das_comparisons(points):
            baselines = [algo for algo in baselines if not algo.startswith("uniform_")]
            if baselines:
                yield ref, baselines, comparison_title

    comparisons = list(improvement_comparisons(experiments))
    if kind == "sample_frac":
        summary_points = experiments
        if partial:
            eligible = [
                exp for exp in experiments if any(
                    sum(ref in row and algo in row for row in exp["results"]) >= min_sims
                    for ref, baselines, _ in comparisons for algo in baselines
                )
            ]
            summary_points = eligible or experiments
        largest = max(summary_points, key=lambda exp: exp["n_cohort"])
        summary_experiments = attach_meta_das_reference(folder, [largest], reference_root)
        trend.plot_mean_evaluation_lift(
            summary_experiments[0], improvement_comparisons(summary_experiments), figures,
            title or trend.sweep_display_title(summary_experiments),
            method_specs=EVALUATION_METHODS, remove_extreme=remove_extreme,
            min_sims=min_sims if partial else 1,
        )
    if mean_improvement_only:
        return
    from analysis import plot_algo_ranking as ranking

    ranking.plot_outcome_rate_ranks(
        experiments, figures, kind, experiment_title=title,
        trim_per_tail=remove_extreme,
        use_available_seeds=partial, min_sims=min_sims if partial else 1,
        method_specs=EVALUATION_METHODS,
    )
    if kind == "sample_frac":
        ranking.plot_experiment_rankings(
            experiments, figures / "mean_rank_sample_frac", experiment_title=title,
            method_specs=EVALUATION_METHODS, require_all_methods=True,
            trim_per_tail=remove_extreme, min_sims=min_sims if partial else 1,
        )
    for ref, baselines, comparison_title in comparisons:
        refresh_comparison(
            experiments, sweep, figures, ref, baselines,
            comparison_title + (" · Partial results" if partial else ""), has_impl,
            remove_extreme=remove_extreme, min_sims=min_sims if partial else 1,
        )


def hillstrom_conversion_action_title(action_label, mu_model_type):
    return f"{action_label} improvement ratio on Hillstrom conversion\nμ = {mu_model_type}"


def refresh_comparison(experiments, sweep, figures, ref, comparators, title, has_impl, *,
                       remove_extreme: int = 0, min_sims: int = 1):
    from analysis import plot_trend as trend

    kind = sweep.kind
    params = experiments[0]["params"]
    slug = trend.comparison_slug(params, ref)
    style_action_panel = (kind == "sample_frac" and ref in trend.DAS_ACTIONS
                          and params.get("dataset") == "hillstrom" and params.get("target_col") == "conversion")
    if style_action_panel:
        title = hillstrom_conversion_action_title(trend.baseline_label(ref), params["mu_model_type"])
    settings = dict(
        sweep=sweep, plot_title=title, slug=slug, das_algo=ref,
        n_sims=int(params.get("N_sim", 100)), fig_dir=figures, filter_outliers=remove_extreme > 0,
        outlier_method="trim", trim_per_tail=remove_extreme, n_std=3, iqr_k=1.5,
    )
    if kind == "treatment_cost":
        trend._run_treatment_cost_plots(experiments, comparators, **settings, panels=EVALUATION_METHODS)
        return
    methods = dict(EVALUATION_METHODS)
    summaries = trend._run_improvement_plots(
        experiments, comparators, **settings, separate_figures=False,
        min_sims=min_sims,
        eval_methods=[method for method in trend.DEFAULT_EVAL_METHODS if method in methods],
    )
    if has_impl:
        summaries.update(trend._run_advantage_plots(
            experiments, comparators, **settings, separate_figures=False,
            min_sims=min_sims,
            stz_variants=tuple((key, fn) for key, fn in trend.STZ_VARIANTS if key in methods),
        ))
    trend.plot_evaluation_panels(
        summaries, sweep=sweep, plot_title=title, fig_dir=figures,
        out_stem=f"{kind}_{settings['slug']}_panels", panels=EVALUATION_METHODS,
        large_legend=style_action_panel,
    )


def remove_replaced_variant_outputs(destination: Path, published: list[Path]) -> None:
    """Remove only old generated files with newly published replacements."""
    from analysis import plot_trend as trend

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
    folder: Path, paths: list[Path], destination: Path, reference_root: Path, min_sims: int,
    *, mean_improvement_only: bool = False, remove_extreme: int = 0, force: bool = False,
) -> int | None:
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / REFRESH_STATE
    # Historical backfills can read checkpoints outside this group.
    signature = None
    if not {"exp_nov_meta", "exp_nov_action_logistic"}.intersection(folder.parts):
        signature = refresh_signature(paths, min_sims, mean_improvement_only, remove_extreme)
        if not force and outputs_current(state_path, signature):
            return None
    state_path.unlink(missing_ok=True)
    from analysis import plot_trend as trend

    with TemporaryDirectory(dir=destination, prefix=".refresh-") as temp:
        stage = Path(temp)
        snapshot = stage / "input" / folder.name
        figures = stage / "figures"
        snapshot.mkdir(parents=True)
        figures.mkdir()
        is_ablation = "ablation" in folder.parts
        loaded = {}
        for path in paths:
            pair = snapshot_checkpoint(path, snapshot)
            if not is_ablation:
                main_path = snapshot / path.name
                main = pair[main_path]
                if path.name.startswith("sample_frac_"):
                    add_group_results(path, main)
                loaded[main_path] = main
                if len(main["results"]) >= min_sims:
                    loaded.update(pair)
        del pair

        def load_snapshot(path):
            if path in loaded:
                return loaded[path]
            return trend._pkl_load(path)

        if is_ablation:
            refresh_ablation([snapshot / path.name for path in paths], figures, min_sims,
                             remove_extreme=remove_extreme)
        else:
            refresh_sweep(
                folder, snapshot, figures, reference_root, min_sims,
                mean_improvement_only=mean_improvement_only, remove_extreme=remove_extreme,
                load_pkl=load_snapshot,
            )
        outputs = [path for path in figures.rglob("*") if path.suffix in {".pdf", ".csv"}]
        if not outputs and mean_improvement_only:
            return 0
        if not any(path.suffix == ".pdf" for path in outputs):
            raise ValueError("No figures were generated")
        published = []
        output_inodes = {}
        dams_dir = dams_generalization_dir(destination)
        for path in outputs:
            base = dams_dir if path.match("ablation_dams_*.pdf") else destination
            output = base / path.relative_to(figures)
            output.parent.mkdir(parents=True, exist_ok=True)
            output_inodes[str(output)] = path.stat().st_ino
            path.replace(output)
            published.append(output)
            if output.name.endswith("_panels.pdf"):
                trend.remove_single_evaluation_figures(output)
            elif output.name == "treatment_cost_mean.pdf":
                output.with_name("treatment_cost_ipw.pdf").unlink(missing_ok=True)
            elif output.name == "mean_improvement_ratio_across_methods.pdf":
                output.with_name("mean_aipw_improvement_ratio.pdf").unlink(missing_ok=True)
        if any(path.name.startswith("estimated_response_rank_") for path in published):
            (destination / "estimated_response_rank.pdf").unlink(missing_ok=True)
        remove_replaced_variant_outputs(destination, published)
        remove_replaced_sample_ablation_outputs(dams_dir, published)
        output_signatures = file_signatures(published)
        if signature is not None and all(
            info and info[-1] == output_inodes[path] for path, info in output_signatures.items()
        ) and signature == refresh_signature(
            paths, min_sims, mean_improvement_only, remove_extreme,
        ):
            state = stage / REFRESH_STATE
            state.write_text(json.dumps({
                "signature": signature, "outputs": output_signatures,
            }))
            state.replace(state_path)
    return len(outputs)


def file_signatures(paths):
    signatures = {}
    for path in sorted(paths):
        try:
            info = path.stat()
        except FileNotFoundError:
            signatures[str(path)] = None
        else:
            signatures[str(path)] = [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]
    return signatures


def refresh_signature(paths, min_sims, mean_improvement_only, remove_extreme):
    sources = zero_cost_sources(paths[0].parent)
    if sources:
        paths = [*paths, *sources]
    sidecars = [path.with_stem(path.stem + "_stz") for path in paths]
    group_parts = [
        part for path in paths if path.name.startswith("sample_frac_")
        for part in path.parent.glob(f".{path.stem}.*.groups/*.part")
    ]
    code = [*REPO_ROOT.glob("*.py"), *(REPO_ROOT / "analysis").glob("*.py")]
    return {
        "files": file_signatures([*paths, *sidecars, *group_parts, *code]),
        "options": [min_sims, mean_improvement_only, remove_extreme],
    }


def outputs_current(state_path, signature):
    try:
        state = json.loads(state_path.read_text())
        return state["signature"] == signature and state["outputs"] == file_signatures(
            Path(path) for path in state["outputs"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fixed_m_folders(root: Path) -> dict[Path, list[Path]]:
    if "fixed_M" in root.parts:
        bases = [root]
    else:
        bases = sorted(root.rglob("ablation/fixed_M"))
    groups = {}
    for base in bases:
        folders = [base, *(p for p in base.iterdir() if p.is_dir())]
        for folder in folders:
            paired = folder / "paired_values.csv"
            seeds = sorted((folder / "seeds").glob("*.csv"))
            if paired.is_file():
                groups[folder] = [paired]
            elif seeds:
                groups[folder] = seeds
    return groups


def refresh_fixed_m(folder, sources, destination, min_sims):
    import numpy as np
    import pandas as pd
    from analysis import plot_fixed_m_diagnostics as plots

    fixed = pd.concat(
        [pd.read_csv(source, dtype={"config_id": str}, float_precision="round_trip")
         for source in sources], ignore_index=True,
    )
    if sources[0].parent.name == "seeds":
        if "config_id" not in fixed or fixed["config_id"].isna().any() or fixed["config_id"].nunique() != 1:
            raise ValueError("Fixed M seed files must have one matching configuration.")
    keys = ["dataset", "mu", "seed", "policy", "M"]
    if fixed.empty or not set(keys + ["segments", "aipw", "root_aipw"]).issubset(fixed.columns):
        raise ValueError("Missing Fixed M data.")
    if (fixed[keys].isna().any().any() or fixed.duplicated(keys).any()
            or set(fixed.dataset) != {folder.name} or folder.name not in plots.DATASETS
            or set(fixed.policy) != set(plots.COLORS) or set(fixed.M) != set(plots.MS)
            or not np.isfinite(fixed[["segments", "aipw", "root_aipw"]]).all().all()):
        raise ValueError("Invalid or duplicate Fixed M records.")
    expected_rows = fixed.mu.nunique() * len(plots.COLORS) * len(plots.MS)
    if not fixed.groupby("seed").size().eq(expected_rows).all():
        raise ValueError("Incomplete Fixed M seed records.")
    if fixed.seed.nunique() < min_sims:
        print(f"[SKIP] Only {fixed.seed.nunique()} completed Fixed M seeds")
        return 0
    fixed["delta_bp"] = (fixed.aipw - fixed.root_aipw) * 1e4
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".refresh-fixed-m-") as temp:
        stage = Path(temp)
        plots.fixed_contrasts(fixed, stage)
        plots.curve_plot(fixed, stage)
        if sources[0].parent.name == "seeds" and (folder / "paired_values.csv").exists():
            print("[SKIP] Full Fixed M results were published during refresh")
            return 0
        outputs = list(stage.iterdir())
        for path in outputs:
            path.replace(destination / path.name)
    print(f"[FIXED M] {fixed.seed.nunique()} saved seeds · {destination}")
    return len(outputs)


def refresh_splitting(source, destination, min_sims):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    data = pd.read_csv(source)
    columns = ["B_minus_A_bp", "D_minus_C_bp", "C_minus_A_bp", "D_minus_B_bp"]
    if (data.empty or data[["mu", "seed"]].isna().any().any()
            or data.duplicated(["mu", "seed"]).any()
            or not np.isfinite(data[columns].to_numpy(dtype=float)).all()):
        raise ValueError("Invalid paired splitting contrasts")
    n = data.seed.nunique()
    if len(data) != n * data.mu.nunique():
        raise ValueError("The μ models have different seed sets")
    if n < min_sims:
        return 0
    means = data.groupby("mu")[columns].mean()
    means.loc["Mean"] = means.mean()
    folder = source.parent
    if folder.name.startswith("cost_"):
        dataset = folder.parents[2].name
        pct = float(folder.parents[1].name.removeprefix("sample_frac_"))
        m = folder.parent.name.removeprefix("M")
        cost = folder.name.removeprefix("cost_")
        title = f"{dataset.title()} · Sample {pct:g}%"
    else:
        # Older experiment roots may still use the flat folder layout.
        m, cost = folder.name[1:].split("_cost_")
        title = folder.parent.name.title()
    labels = [f"Splitting at M = {m}\nB − A", "Splitting with DAMS\nD − C",
              "DAMS on predictive\nC − A", "DAMS on DAS\nD − B"]
    limit = np.abs(means.values).max() or 1
    fig, ax = plt.subplots(figsize=(9, 2.2 + .43 * len(means)), layout="constrained")
    try:
        ax.imshow(means.values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(len(means)), means.index)
        ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=8)
        ax.set_title(f"{title} · Decision-aware splitting · Cost = {cost}\n"
                     f"Mean paired AIPW difference (bp) across {n} seeds per μ", pad=15)
        ax.axhline(len(means) - 1.5, color="#263848", lw=1)
        ax.axvline(1.5, color="white", lw=2)
        for (i, j), value in np.ndenumerate(means.values):
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center",
                    color="white" if abs(value) > .6 * limit else "#132539",
                    weight="bold" if i == len(means) - 1 else "normal")
        ax.set_xlabel("A / C = predictive split     ·     B / D = decision-aware split"
                      "\nA / B = fixed M     ·     C / D = DAMS", labelpad=12)
        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination) as tmp:
            path = Path(tmp) / "splitting_ablation.pdf"
            fig.savefig(path)
            path.replace(destination / path.name)
    finally:
        plt.close(fig)
    return 1


def refresh_group(group, *, root, output_root, reference, args) -> bool:
    folder, paths = group
    print(f"[GROUP] {folder} ({len(paths)} checkpoints)", flush=True)
    if args.dry_run:
        return True
    try:
        destination = output_root / folder.relative_to(root)
        if paths[0].name == "paired_contrasts.csv":
            count = refresh_splitting(paths[0], destination, args.min_sims)
        elif paths[0].suffix == ".csv":
            count = refresh_fixed_m(folder, paths, destination, args.min_sims)
        else:
            count = refresh_folder(
                folder, paths, destination, reference, args.min_sims,
                mean_improvement_only=args.mean_improvement_only, remove_extreme=args.remove_extreme,
                force=args.force,
            )
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[ERROR] {folder}: {exc}", file=sys.stderr, flush=True)
        return False
    if count is None:
        status = "[SKIP] Figures are up to date"
    elif count:
        status = f"[OK] Updated {count} files"
    else:
        status = "[SKIP] No paired improvement comparisons"
    print(f"{status} · {folder}", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment group or directory containing multiple groups")
    parser.add_argument("--reference-root", type=Path, default=REPO_ROOT / "exp_nov",
                        help="Historical results for the logistic sample sweeps")
    parser.add_argument("--output-root", type=Path, help="Write figures to a separate directory tree")
    parser.add_argument("--min-sims", type=int, default=1, help="Minimum saved simulations per point")
    parser.add_argument("-j", "--jobs", type=int, default=8,
                        help="Maximum experiment folders to refresh in parallel (default: 8)")
    parser.add_argument("--dry-run", action="store_true", help="List groups without redrawing")
    parser.add_argument("--include-all", action="store_true",
                        help="Include the full-cohort sample_frac_all tier, including tuning rows")
    parser.add_argument("--force", action="store_true", help="Redraw even if the inputs and options are unchanged")
    parser.add_argument("--mean-improvement-only", "--mean-aipw-only", action="store_true",
                        help="Refresh only the improvement summary across evaluation methods at the largest sample size")
    parser.add_argument("--remove-extreme", nargs="?", const=1, default=0, type=int, metavar="N",
                        help="Trim N observations from each tail in improvement and ranking figures (default with flag: 1)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.remove_extreme < 0:
        parser.error("--remove-extreme requires a nonnegative integer")
    root = args.root.expanduser().resolve()
    if not root.is_dir() or args.min_sims < 1:
        parser.error("ROOT must be a directory and --min-sims must be positive")
    groups = experiment_folders(root, include_all=args.include_all)
    if not args.mean_improvement_only:
        groups.update(fixed_m_folders(root))
        for path in sorted(root.rglob("paired_contrasts.csv")):
            if "decision_aware_splitting" in path.parts:
                groups[path.parent] = [path]
    if args.mean_improvement_only:
        groups = {
            folder: paths for folder, paths in groups.items()
            if "ablation" not in folder.parts and any(p.name.startswith("sample_frac_") for p in paths)
        }
    if not groups:
        if not args.include_all and any(root.rglob("sample_frac_all.pkl")):
            print("[SKIP] Only the all tier is available. Use --include-all to plot it.")
            return 0
        parser.error(f"No sample, pilot, treatment-cost, or ablation results in {root}")
    reference = args.reference_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve() if args.output_root else root
    workers = min(args.jobs, len(groups))
    refresh = partial(refresh_group, root=root, output_root=output_root, reference=reference, args=args)
    if args.dry_run or workers == 1:
        failures = sum(not ok for ok in map(refresh, groups.items()))
    else:
        # Keep each folder's plots and cache together, and isolate Matplotlib state.
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            failures = sum(not ok for ok in pool.map(refresh, groups.items()))
    if failures:
        print(f"{failures} of {len(groups)} groups failed", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
