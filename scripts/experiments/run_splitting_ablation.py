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

CELLS = ("A", "B", "C", "D")


DATASETS = (*fm.UNIFORM, "lazada")


def lazada_inputs(root, mu_types):
    # Refit both trees from scratch. Main-run results need not be complete.
    directory = root / "lazada" / "response"
    pattern = "*/sample_frac_with_fixed_0.50_pilot_frac/sample_frac_025.pkl"
    runs = []
    plan = None
    for path in sorted(directory.glob(pattern)):
        mu = path.parents[1].name
        if mu_types and mu not in mu_types:
            continue
        p = fm._pkl_load(path)["params"]
        expected = dict(dataset="lazada", target_col="response", mu_model_type=mu,
                        sample_frac=.25, pilot_frac=.5, treatment_cost=0,
                        data_split=split_metadata("lazada"), action_method=fm.DIM,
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
        raise ValueError(f"Check Lazada checkpoints in {directory}. Found {sorted(found)}")
    return [("lazada", seed, runs) for seed in plan]


def make_tree(tree_class, X, D, y, gamma, params, cost, thresholds):
    return tree_class(X, y, D, gamma, thresholds, params["min_leaf_size"],
                      params["value_type"], fm.DIM, treatment_cost=cost,
                      standardize_variance=True)


def leaf_actions(tree, X, D, y, cost):
    return fm.seg.estimate_segment_policy(X, y, D, tree.assign(X), method=fm.DIM,
                                          treatment_cost=cost)


def fit_levels(raw, params, levels, cost):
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
    classes = (PredictiveSplitTree, DASTree)
    scores = np.empty((2, len(folds), len(fm.MS)))
    for i, (tr, va, g_train, g_val) in enumerate(folds):
        X_tr, D_tr, y_tr = X[tr], D[tr], y[tr]
        X_va, D_va, y_va = X[va], D[va], y[va]
        thresholds = fm.seg.dast_candidate_thresholds(X_tr)
        for c, tree_class in enumerate(classes):
            tree = make_tree(tree_class, X_tr, D_tr, y_tr, g_train, params, cost, thresholds)
            for j, _ in enumerate(tree.iter_leaf_counts(fm.MS)):
                scores[c, i, j] = dams_score(
                    tree, X_va, D_va, y_va, g_val, leaf_actions(tree, X_tr, D_tr, y_tr, cost),
                    params.get("value_type_dams", params["value_type"]), treatment_cost=cost,
                )
    mean_scores = scores.mean(axis=1)
    if not np.isfinite(mean_scores).all():
        raise ValueError("Non-finite DAMS score")
    np.testing.assert_allclose(mean_scores[0, 0], mean_scores[1, 0], atol=1e-12, rtol=0)
    selected = [fm.MS[j] for j in mean_scores.argmax(axis=1)]

    thresholds = fm.seg.dast_candidate_thresholds(X)
    gamma_impl = compute_dr_gamma_matrix(T, E, z, models)
    rows = {m: [] for m in levels}
    root_actions = []
    for c, tree_class in enumerate(classes):
        tree = make_tree(tree_class, X, D, y, gamma, params, cost, thresholds)
        targets = {1, *levels, selected[c]}
        evaluations = {}
        for m in tree.iter_leaf_counts(targets):
            action = leaf_actions(tree, X, D, y, cost)[tree.assign(T)]
            if m == 1:
                root_actions.append(int(action[0]))
            value = gamma_impl[np.arange(len(action)), action].mean() - cost * (action != 0).mean()
            evaluations[m] = (len(tree.leaf_nodes), float(value))
        for fixed_m in levels:
            for cell, m in ((CELLS[c], fixed_m), (CELLS[c + 2], selected[c])):
                leaves, aipw = evaluations[m]
                rows[fixed_m].append(dict(cell=cell, M=m, leaves=leaves, aipw=aipw,
                                          root_aipw=evaluations[1][1]))
    if root_actions[0] != root_actions[1]:
        raise ValueError("The two one-leaf policies chose different actions")
    return rows


@lru_cache(maxsize=1)
def cohort(ds, seed, frac):
    if ds == "lazada":
        return fm.du.load_lazada(frac, seed, "response")
    return fm.cohort(ds, seed, frac)


def run_model(ds, seed, params, levels, cost):
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        raw = cohort(ds, seed, params["sample_frac"])
        return fit_levels(raw, params, levels, cost)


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


def read_checkpoint(path, seed, models, config_id):
    frame = pd.read_csv(path, dtype={"config_id": str}, float_precision="round_trip")
    expected = {(mu, cell) for mu in models for cell in CELLS}
    if (len(frame) != len(expected) or not frame.pop("config_id").eq(config_id).all()
            or not frame.seed.eq(seed).all() or set(zip(frame.mu, frame.cell)) != expected):
        raise ValueError(f"{path} does not match this run. Check the configuration before recomputing.")
    return frame


def run(args, jobs, outputs, ids):
    models = [p["mu_model_type"] for p, _ in jobs[0][2]]
    seeds = [seed for _, seed, _ in jobs]
    frames = {m: {} for m in outputs}
    parts = {m: {} for m in outputs}
    pending = []
    for _, seed, runs in jobs:
        for m, output in outputs.items():
            path = output / "seeds" / f"{seed}.csv"
            if args.resume and path.exists():
                frames[m][seed] = read_checkpoint(path, seed, models, ids[m])
            else:
                parts[m][seed] = {}
        for params, _ in runs:
            mu = params["mu_model_type"]
            missing = []
            for m, output in outputs.items():
                if seed in frames[m]:
                    continue
                path = output / "seeds" / "partial" / f"{seed}_{mu}.csv"
                if args.resume and path.exists():
                    parts[m][seed][mu] = read_checkpoint(path, seed, [mu], ids[m])
                else:
                    missing.append(m)
            if missing:
                pending.append((seed, params, missing))

    def consolidate(m, seed):
        pieces = parts[m][seed]
        if len(pieces) != len(models):
            return
        frame = pd.concat([pieces[mu] for mu in models], ignore_index=True)
        cache = outputs[m] / "seeds"
        write_csv(frame.assign(config_id=ids[m]), cache / f"{seed}.csv")
        frames[m][seed] = frame
        del parts[m][seed]
        for mu in models:
            (cache / "partial" / f"{seed}_{mu}.csv").unlink(missing_ok=True)

    def progress(m, complete=False):
        done = len(frames[m]) * len(models) + sum(map(len, parts[m].values()))
        report("Decision-Aware Splitting 消融", outputs[m] / "summary.csv", args.dataset,
               jobs[0][2][0][0]["target_col"], f"{len(models)} 个 μ", done, len(jobs) * len(models),
               f"Fixed M={m} · {len(frames[m])}/{len(seeds)} seeds · DAMS M=1–8 · DiM · cost={args.cost:g}",
               complete=complete)

    for m in outputs:
        for seed in list(parts[m]):
            consolidate(m, seed)
        progress(m)
    if pending:
        if args.dataset == "criteo":
            fm.du.read_criteo_data("conversion", source="local")
        with ProcessPoolExecutor(min(args.jobs, len(pending))) as pool:
            futures = {pool.submit(run_model, args.dataset, seed, p, levels, args.cost):
                       (seed, p["mu_model_type"]) for seed, p, levels in pending}
            for i, future in enumerate(as_completed(futures), 1):
                seed, mu = futures[future]
                for m, rows in future.result().items():
                    frame = pd.DataFrame([dict(seed=seed, mu=mu, **row) for row in rows])
                    path = outputs[m] / "seeds" / "partial" / f"{seed}_{mu}.csv"
                    write_csv(frame.assign(config_id=ids[m]), path)
                    parts[m][seed][mu] = frame
                    consolidate(m, seed)
                    progress(m)
                print(f"{i}/{len(pending)} seed={seed} μ={mu}", flush=True)

    for m, output in outputs.items():
        frame = pd.concat([frames[m][seed] for seed in seeds], ignore_index=True)
        write_csv(frame, output / "paired_values.csv")
        summarize(frame, output, m)
        progress(m, complete=True)
        print(output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    env = os.environ.get
    parser.add_argument("--dataset", choices=DATASETS, default=env("DATASET", "hillstrom"))
    parser.add_argument("--exp-root", type=Path, default=env("EXP_ROOT", "exp_jan_scale"))
    parser.add_argument("--fixed-m", type=int, choices=fm.MS, default=env("FIXED_M", "4"))
    parser.add_argument("--levels", nargs="+", type=int, choices=fm.MS)
    parser.add_argument("--cost", type=float, default=env("TREATMENT_COST", "0"))
    parser.add_argument("--jobs", type=int, default=env("JOBS", "4"))
    parser.add_argument("--n-sim", type=int, default=env("N_SIM") or None)
    parser.add_argument("--resume", type=int, choices=[0, 1], default=env("RESUME", "1"))
    parser.add_argument("--mu", nargs="+", default=env("MU_MODEL_TYPES", env("MU_MODEL_TYPE", "")).split())
    args = parser.parse_args()
    if (args.jobs < 1 or not np.isfinite(args.cost) or args.cost < 0
            or args.fixed_m not in fm.MS or args.resume not in (0, 1)
            or args.dataset not in DATASETS):
        parser.error("Use a supported dataset, M=1–8, JOBS >= 1, RESUME=0 or 1 and finite nonnegative cost")
    jobs = (lazada_inputs(args.exp_root, args.mu) if args.dataset == "lazada"
            else fm.inputs(args.dataset, exp_root=args.exp_root, mu_types=args.mu))
    if args.n_sim is not None and not 1 <= args.n_sim <= len(jobs):
        parser.error(f"N_SIM must be 1..{len(jobs)}")
    jobs = jobs[:args.n_sim]
    fields = ("mu_model_type", "ope_mu_hparams", "min_leaf_size", "value_type",
              "value_type_dams", "sample_frac", "pilot_frac", "data_split", "n_folds_dams",
              "dams_inner_crossfit_folds")
    params = [{k: p.get(k) for k in fields} for p, _ in jobs[0][2]]
    levels = sorted(set(args.levels or [args.fixed_m]))
    code = hashlib.sha256()
    for name in ("scripts/experiments/run_splitting_ablation.py", "analysis/splitting_ablation.py",
                 "dast.py", "dast_prefix.py", "segmentation.py", "scoring.py", "data_utils.py",
                 "cohort_split.py", "evaluation.py", "estimation.py", "outcome_model.py"):
        code.update((fm.ROOT / name).read_bytes())
    root = args.exp_root / "ablation" / "decision_aware_splitting" / args.dataset
    outputs = {m: root / f"M{m}_cost_{args.cost:g}" for m in levels}
    ids = {}
    with contextlib.ExitStack() as locks:
        for m, output in outputs.items():
            identity = code.copy()
            identity.update(json.dumps([args.dataset, m, args.cost, params],
                                       sort_keys=True, default=str).encode())
            ids[m] = identity.hexdigest()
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
