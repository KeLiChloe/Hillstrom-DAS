"""Compare predictive and decision-aware splitting, with fixed M and with DAMS."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis import diagnose_fixed_m as fm
from analysis.splitting_ablation import PredictiveSplitTree
from experiment_progress import report
from cohort_split import split_metadata

import numpy as np
import pandas as pd
from dast import DASTree
from evaluation import compute_dr_gamma_matrix
from scoring import dams_score
from estimation import _observed_action_means, _cost_adjusted_argmax

CELLS = ("A", "B", "C", "D")


DEFAULT_FRACTIONS = {"hillstrom": 1.0, "criteo": .10, "lazada": .25}
DATASETS = tuple(DEFAULT_FRACTIONS)


def sample_tag(fraction):
    if not 0 < fraction <= 1 or float(f"{fraction:.3f}") != fraction:
        raise ValueError("SAMPLE_FRAC must be in (0, 1] with at most three decimal places")
    return f"sample_frac_{fraction * 100:05.1f}".removesuffix(".0")


def output_folder(root, dataset, fraction, m, cost):
    return (root / "ablation" / "decision_aware_splitting" / dataset
            / sample_tag(fraction) / f"M{m}" / f"cost_{cost:g}")


def sample_inputs(root, dataset, mu_types, fraction):
    # Refit both trees from scratch. Main-run results need not be complete.
    target = "response" if dataset == "lazada" else "conversion"
    directory = root / dataset / target
    pattern = f"*/sample_frac_with_fixed_0.50_pilot_frac/{sample_tag(fraction)}.pkl"
    runs = []
    plan = None
    for path in sorted(directory.glob(pattern)):
        mu = path.parents[1].name
        if mu_types and mu not in mu_types:
            continue
        p = fm._pkl_load(path)["params"]
        expected = dict(dataset=dataset, target_col=target, mu_model_type=mu,
                        sample_frac=fraction, pilot_frac=.5, treatment_cost=0,
                        data_split=split_metadata(dataset), action_method=fm.DIM,
                        training_only_scaling=True, dams_mu_protocol="fold_training_only")
        for key, value in expected.items():
            if p[key] != value:
                raise ValueError(f"{path}: unexpected {key}={p[key]}")
        if p.get("mu_crossfit_folds") or tuple(p["M_candidates"]) != fm.MS:
            raise ValueError(f"Unsupported cross-fitting or M grid in {path}")
        seeds = p["seed_plan"]
        if (not seeds or len(set(seeds)) != p["N_sim"] or len(set(seeds)) != len(seeds)
                or (plan is not None and seeds != plan)):
            raise ValueError(f"Incomplete or inconsistent seed plan in {path}")
        plan = seeds
        runs.append((p, None))
    found = {p["mu_model_type"] for p, _ in runs}
    if (mu_types and found != set(mu_types)) or (not mu_types and len(found) != 8):
        raise ValueError(f"Check {dataset} checkpoints in {directory}. Found {sorted(found)}")
    return [(dataset, seed, runs) for seed in plan]


def make_tree(tree_class, X, D, y, gamma, params, cost, thresholds):
    return tree_class(X, y, D, gamma, thresholds, params["min_leaf_size"],
                      params["value_type"], fm.DIM, treatment_cost=cost,
                      standardize_variance=True)


def policies(X, D, y, gamma, params, test, targets):
    """Yield each requested policy before advancing the mutable tree to its next M."""
    thresholds = fm.seg.dast_candidate_thresholds(X)
    arms = np.unique(D)
    # Predictive splits and tie breaks ignore cost. DAS splits depend on it.
    groups = [(0, PredictiveSplitTree, tuple(targets))]
    groups.extend((1, DASTree, (cost,)) for cost in targets)
    for c, tree_class, costs in groups:
        tree = make_tree(tree_class, X, D, y, gamma, params, costs[0], thresholds)
        levels = sorted(set().union(*(targets[cost][c] for cost in costs)))
        for m in tree.iter_leaf_counts(levels):
            train_labels = tree.assign(X)
            test_labels = tree.assign(test)
            means = []
            for label in range(len(tree.leaf_nodes)):
                mask = train_labels == label
                means.append(_observed_action_means(y[mask], D[mask], arms))
            for cost in costs:
                if m in targets[cost][c]:
                    actions = np.array([_cost_adjusted_argmax(row, arms, cost) for row in means])
                    yield cost, c, m, tree, actions, test_labels


def fit_costs(raw, params, requested):
    """Fit one seed × μ. requested maps each missing cost to its missing fixed M levels."""
    mu = params["mu_model_type"]
    hp = params["ope_mu_hparams"]
    X, T, D, E, y, z, models, gamma = fm.du.prepare_pilot_impl(
        *raw, params["pilot_frac"], mu, mu_hparams=hp, target=params["target_col"],
    )
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Predictive splitting requires binary outcomes")
    folds = fm.seg.prepare_dams_fold_scores(
        X, D, y, mu, hp, n_folds=params["n_folds_dams"],
        inner_crossfit_folds=params.get("dams_inner_crossfit_folds"), target=params["target_col"],
    )
    scores = {cost: np.empty((2, len(folds), len(fm.MS))) for cost in requested}
    cv_targets = {cost: (fm.MS, fm.MS) for cost in requested}
    index = {m: j for j, m in enumerate(fm.MS)}
    for i, (tr, va, g_train, g_val) in enumerate(folds):
        X_tr, D_tr, y_tr = X[tr], D[tr], y[tr]
        X_va, D_va, y_va = X[va], D[va], y[va]
        for cost, c, m, tree, actions, labels in policies(
                X_tr, D_tr, y_tr, g_train, params, X_va, cv_targets):
            scores[cost][c, i, index[m]] = dams_score(
                tree, X_va, D_va, y_va, g_val, actions,
                params.get("value_type_dams", params["value_type"]), treatment_cost=cost,
                validation_labels=labels,
            )

    selected = {}
    targets = {}
    for cost, levels in requested.items():
        mean_scores = scores[cost].mean(axis=1)
        if not np.isfinite(mean_scores).all():
            raise ValueError(f"Non-finite DAMS score at cost {cost}")
        np.testing.assert_allclose(mean_scores[0, 0], mean_scores[1, 0], atol=1e-12, rtol=0)
        selected[cost] = [fm.MS[j] for j in mean_scores.argmax(axis=1)]
        targets[cost] = [{1, *levels, best} for best in selected[cost]]

    gamma_impl = compute_dr_gamma_matrix(T, E, z, models)
    evaluations = {}
    roots = {}
    for cost, c, m, tree, actions, labels in policies(X, D, y, gamma, params, T, targets):
        action = actions[labels]
        if m == 1:
            roots[cost, c] = int(action[0])
        value = gamma_impl[np.arange(len(action)), action].mean() - cost * (action != 0).mean()
        evaluations[cost, c, m] = (len(tree.leaf_nodes), float(value))

    rows = {}
    for cost, levels in requested.items():
        if roots[cost, 0] != roots[cost, 1]:
            raise ValueError(f"The two one-leaf policies chose different actions at cost {cost}")
        for fixed_m in levels:
            rows[cost, fixed_m] = []
            for c, best in enumerate(selected[cost]):
                for cell, m in ((CELLS[c], fixed_m), (CELLS[c + 2], best)):
                    leaves, aipw = evaluations[cost, c, m]
                    rows[cost, fixed_m].append(dict(cell=cell, M=m, leaves=leaves, aipw=aipw,
                                                    root_aipw=evaluations[cost, c, 1][1]))
    return rows


def fit_levels(raw, params, levels, cost):
    return {m: rows for (_, m), rows in fit_costs(raw, params, {cost: levels}).items()}


@lru_cache(maxsize=1)
def cohort(ds, seed, frac):
    if ds == "lazada":
        return fm.du.load_lazada(frac, seed, "response")
    return fm.cohort(ds, seed, frac)


def run_model(ds, seed, params, requested):
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        raw = cohort(ds, seed, params["sample_frac"])
        return fit_costs(raw, params, requested)


def write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def summarize(frame, output, fixed_m):
    keys = ["mu", "seed"]
    values = frame.pivot(index=keys, columns="cell", values="aipw")
    leaves = frame.pivot(index=keys, columns="cell", values="leaves")
    paired = values.assign(**{
        "B_minus_A_bp": (values.B - values.A) * 1e4,
        "D_minus_C_bp": (values.D - values.C) * 1e4,
        "D_minus_B_bp": (values.D - values.B) * 1e4,
        "C_minus_A_bp": (values.C - values.A) * 1e4,
        "both_fixed_reached_M": (leaves.A == fixed_m) & (leaves.B == fixed_m),
    })
    write_csv(paired.reset_index(), output / "paired_contrasts.csv")
    summaries = []
    for column in (c for c in paired if c.endswith("_bp")):
        subset = paired[column]
        summaries.append(dict(contrast=column, subset="all", pairs=len(subset), mean_bp=subset.mean()))
        if column == "B_minus_A_bp":
            exact = subset[paired.both_fixed_reached_M]
            summaries.append(dict(contrast=column, subset="both_reached_M", pairs=len(exact), mean_bp=exact.mean()))
    write_csv(pd.DataFrame(summaries), output / "summary.csv")


def read_checkpoint(path, seed, models, config_id, *, fixed_m=None):
    frame = pd.read_csv(path, dtype={"config_id": str}, float_precision="round_trip")
    expected = {(mu, cell) for mu in models for cell in CELLS}
    numeric = ["M", "leaves", "aipw", "root_aipw"]
    if (not {"config_id", "seed", "mu", "cell", *numeric}.issubset(frame)
            or len(frame) != len(expected) or not frame.pop("config_id").eq(config_id).all()
            or not frame.seed.eq(seed).all() or set(zip(frame.mu, frame.cell)) != expected
            or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all()
            or not frame.M.isin(fm.MS).all() or not frame.leaves.isin(fm.MS).all()
            or (frame.leaves > frame.M).any()
            or (fixed_m is not None and not frame.loc[frame.cell.isin(["A", "B"]), "M"].eq(fixed_m).all())
            or not frame.groupby("mu").root_aipw.nunique().eq(1).all()):
        raise ValueError(f"{path} does not match this run. Check the configuration before recomputing.")
    return frame


def run(args, jobs, outputs, ids):
    models = [p["mu_model_type"] for p, _ in jobs[0][2]]
    seeds = [seed for _, seed, _ in jobs]
    frames = {key: {} for key in outputs}
    parts = {key: {} for key in outputs}
    pending = []
    if args.resume:
        # A smaller test run must not replace a previously published full summary.
        planned = {(seed, mu) for seed in seeds for mu in models}
        for output in outputs.values():
            path = output / "paired_values.csv"
            if path.exists():
                published = pd.read_csv(path, usecols=["seed", "mu"])
                if not set(zip(published.seed, published.mu)) <= planned:
                    raise ValueError(f"Resume would drop saved seeds or models from {path}. "
                                     "Use the full seed and model selection.")
    for _, seed, runs in jobs:
        for key, output in outputs.items():
            path = output / "seeds" / f"{seed}.csv"
            if args.resume and path.exists():
                frames[key][seed] = read_checkpoint(path, seed, models, ids[key], fixed_m=key[1])
            else:
                parts[key][seed] = {}
        for params, _ in runs:
            mu = params["mu_model_type"]
            missing = {}
            for key, output in outputs.items():
                if seed in frames[key]:
                    continue
                path = output / "seeds" / "partial" / f"{seed}_{mu}.csv"
                if args.resume and path.exists():
                    parts[key][seed][mu] = read_checkpoint(path, seed, [mu], ids[key], fixed_m=key[1])
                else:
                    cost, m = key
                    missing.setdefault(cost, []).append(m)
            if missing:
                pending.append((seed, params, missing))

    def consolidate(key, seed):
        pieces = parts[key][seed]
        if len(pieces) != len(models):
            return
        frame = pd.concat([pieces[mu] for mu in models], ignore_index=True)
        cache = outputs[key] / "seeds"
        write_csv(frame.assign(config_id=ids[key]), cache / f"{seed}.csv")
        frames[key][seed] = frame
        del parts[key][seed]
        for mu in models:
            (cache / "partial" / f"{seed}_{mu}.csv").unlink(missing_ok=True)

    def progress(key, complete=False):
        cost, m = key
        done = len(frames[key]) * len(models) + sum(map(len, parts[key].values()))
        report("Decision-Aware Splitting 消融", outputs[key] / "summary.csv", args.dataset,
               jobs[0][2][0][0]["target_col"], f"{len(models)} 个 μ", done, len(jobs) * len(models),
               f"{outputs[key].parents[1].name} · Fixed M={m} · {len(frames[key])}/{len(seeds)} seeds · DAMS M=1–8 · DiM · cost={cost:g}",
               complete=complete)

    for key in outputs:
        for seed in list(parts[key]):
            consolidate(key, seed)
        progress(key)
    if pending:
        if args.dataset == "criteo":
            fm.du.read_criteo_data("conversion", source="local")
        with ProcessPoolExecutor(min(args.jobs, len(pending))) as pool:
            futures = {pool.submit(run_model, args.dataset, seed, p, requested):
                       (seed, p["mu_model_type"]) for seed, p, requested in pending}
            for i, future in enumerate(as_completed(futures), 1):
                seed, mu = futures[future]
                for key, rows in future.result().items():
                    frame = pd.DataFrame([dict(seed=seed, mu=mu, **row) for row in rows])
                    path = outputs[key] / "seeds" / "partial" / f"{seed}_{mu}.csv"
                    write_csv(frame.assign(config_id=ids[key]), path)
                    parts[key][seed][mu] = frame
                    consolidate(key, seed)
                    progress(key)
                print(f"{i}/{len(pending)} seed={seed} μ={mu}", flush=True)

    for key, output in outputs.items():
        frame = pd.concat([frames[key][seed] for seed in seeds], ignore_index=True)
        write_csv(frame, output / "paired_values.csv")
        summarize(frame, output, key[1])
        progress(key, complete=True)
        print(output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    env = os.environ.get
    parser.add_argument("--dataset", choices=DATASETS, default=env("DATASET", "hillstrom"))
    parser.add_argument("--sample-frac", type=float, default=env("SAMPLE_FRAC"))
    parser.add_argument("--exp-root", type=Path, default=env("EXP_ROOT", "exp_jan_scale"))
    parser.add_argument("--fixed-m", type=int, choices=fm.MS, default=env("FIXED_M", "4"))
    parser.add_argument("--levels", nargs="+", type=int, choices=fm.MS)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--cost", type=float, default=env("TREATMENT_COST", "0"))
    grid.add_argument("--costs", nargs="+", type=float)
    parser.add_argument("--jobs", type=int, default=env("JOBS", "4"))
    parser.add_argument("--n-sim", type=int, default=env("N_SIM") or None)
    parser.add_argument("--resume", type=int, choices=[0, 1], default=env("RESUME", "1"))
    parser.add_argument("--mu", nargs="+", default=env("MU_MODEL_TYPES", env("MU_MODEL_TYPE", "")).split())
    args = parser.parse_args()
    costs = args.costs or [args.cost]
    if len({f"{cost:g}" for cost in costs}) != len(costs) or len(set(costs)) != len(costs):
        parser.error("Costs must be distinct and have unique output directories")
    if (args.jobs < 1 or any(not np.isfinite(c) or c < 0 for c in costs)
            or args.fixed_m not in fm.MS or args.resume not in (0, 1)
            or args.dataset not in DATASETS):
        parser.error("Use a supported dataset, M=1–8, JOBS >= 1, RESUME=0 or 1 and finite nonnegative cost")
    fraction = DEFAULT_FRACTIONS[args.dataset] if args.sample_frac is None else args.sample_frac
    try:
        jobs = sample_inputs(args.exp_root, args.dataset, args.mu, fraction)
    except ValueError as exc:
        parser.error(str(exc))
    if args.n_sim is not None and not 1 <= args.n_sim <= len(jobs):
        parser.error(f"N_SIM must be 1..{len(jobs)}")
    jobs = jobs[:args.n_sim]
    fields = ("mu_model_type", "ope_mu_hparams", "min_leaf_size", "value_type",
              "value_type_dams", "sample_frac", "pilot_frac", "data_split", "n_folds_dams",
              "dams_inner_crossfit_folds")
    params = [{k: p.get(k) for k in fields} for p, _ in jobs[0][2]]
    levels = sorted(set(args.levels or [args.fixed_m]))
    code = hashlib.sha256()
    for name in (Path(__file__).resolve(), "analysis/splitting_ablation.py",
                 "dast.py", "dast_prefix.py", "segmentation.py", "scoring.py", "data_utils.py",
                 "cohort_split.py", "evaluation.py", "estimation.py", "outcome_model.py"):
        code.update((fm.ROOT / name).read_bytes())
    outputs = {(cost, m): output_folder(args.exp_root, args.dataset, fraction, m, cost)
               for cost in costs for m in levels}
    ids = {}
    with contextlib.ExitStack() as locks:
        for key, output in outputs.items():
            cost, m = key
            identity = code.copy()
            identity.update(json.dumps([args.dataset, m, cost, params],
                                       sort_keys=True, default=str).encode())
            ids[key] = identity.hexdigest()
            # A layout-only migration can retain the original seed files verbatim.
            # Accept the previous ID only for the exact verified configuration.
            migration = output / "seeds" / "layout_migration.json"
            if migration.is_file():
                mapping = json.loads(migration.read_text())
                if mapping["current"] == ids[key]:
                    ids[key] = mapping["previous"]
            cache = output / "seeds"
            (cache / "partial").mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((cache / ".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"An ablation is already running in {output}")
        run(args, jobs, outputs, ids)


if __name__ == "__main__":
    main()
