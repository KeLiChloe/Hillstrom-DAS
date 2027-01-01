"""Paired zero-cost conversion diagnostics for exp_jan_scale, independent of production output."""
import argparse
import contextlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from analysis.fixed_m_progress import track
from clr import DEFAULT_CLR_TRIES, DEFAULT_CLR_WARM_START
import data_utils as du
import segmentation as seg
from evaluation import evaluate_policy_dr, _build_mu_matrix
from analysis.plot_algo_ranking import _pkl_load

OUT = ROOT / "exp_jan_scale" / "fixed_M_diagnostics"
MS = tuple(range(1, 9))
DIM = "diff_in_means"
UNIFORM = {"hillstrom": ["uniform_no_email", "uniform_mens_email", "uniform_womens_email"],
           "criteo": ["uniform_control", "uniform_treatment"]}


def inputs(ds, *, exp_root=ROOT / "exp_jan_scale", mu_types=None):
    runs = {}
    pct = "100" if ds == "hillstrom" else "010"
    pattern = f"*/sample_frac_with_fixed_0.50_pilot_frac/sample_frac_{pct}.pkl"
    for path in sorted((exp_root / ds / "conversion").glob(pattern)):
        if mu_types and path.parents[1].name not in mu_types:
            continue
        data = _pkl_load(path)
        p = data["params"].copy()
        if p["mu_model_type"] != path.parents[1].name:
            raise ValueError(f"Unexpected outcome model in {path}")
        p.setdefault("clr_num_tries", DEFAULT_CLR_TRIES)
        p.setdefault("clr_warm_start", DEFAULT_CLR_WARM_START)
        assert p["dataset"] == ds and p["target_col"] == "conversion"
        assert p["training_only_scaling"] and p["raw_forest_inputs"] and p["standardize_clusters"]
        assert not p["treatment_cost"] and p["pilot_frac"] == .5 and not p["mu_crossfit_folds"]
        assert p["gmm_covariance_type"] == "diag" and p["fast_clustering"]
        assert p["sample_frac"] == (1 if ds == "hillstrom" else .1)
        assert p["action_method"] == DIM and tuple(p["M_candidates"]) == MS
        rows = {r["seed"]: r for r in data["results"]}
        assert len(rows) == len(data["results"])
        runs[p["mu_model_type"]] = p, rows
    if (mu_types and set(runs) != set(mu_types)) or (not mu_types and len(runs) != 8):
        raise ValueError(f"Check sample fraction checkpoints for {ds}. Found {sorted(runs)}")
    seeds = set.intersection(*(set(rows) for p, rows in runs.values()))
    first = next(iter(runs.values()))[0]
    plan = first.get("seed_plan") or sorted(seeds)
    if not seeds or not seeds.issubset(plan) or len(plan) != len(set(plan)):
        raise ValueError("Missing or inconsistent common seeds")
    return [(ds, seed, [(p, rows[seed]) for p, rows in runs.values()]) for seed in plan if seed in seeds]


def cohort(ds, seed, frac):
    if ds == "criteo":
        return du.load_criteo(frac, seed, "conversion", criteo_source="local")
    return du.load_hillstrom(frac, seed, "conversion", standardize=False)


def labels(model, X, T, D, y):
    train = model.assign(X)
    actions = seg.estimate_segment_policy(X, y, D, train, method=DIM)
    return actions[model.assign(T)], len(np.unique(train))


def baseline_curves(X, T, D, y, seed, configs):
    """Fit the full-pilot candidates only. M=1 always means a genuine single segment."""
    candidates = {}
    loss_cache = {}
    track(seed, "MST")
    thresholds = seg._mst_candidate_thresholds(X)
    for leaf in sorted({p["min_leaf_size"] for p in configs}):
        tree = seg.MSTree(X, y, D, thresholds, leaf, 3, standardize_logistic=True)
        tree.build(split_loss_cache=loss_cache)
        for m in MS[1:]:
            pruned = tree.at_depth(int(np.ceil(np.log2(m))))
            pruned.prune_to_M(m, legacy_variance_ties=False)
            candidates["MST", leaf, m] = labels(pruned, X, T, D, y)
    for m in MS[1:]:
        for name, model in [("K-Means", seg.KMeansSeg(m, seed)),
                            ("GMM", seg.GMMSeg(m, "diag", seed))]:
            track(seed, name)
            model.fit(X, standardize=True)
            candidates[name, None, m] = labels(model, X, T, D, y)
        for tries, warm in sorted({(p["clr_num_tries"], p["clr_warm_start"]) for p in configs}):
            track(seed, "CLR")
            model = seg.CLRSeg(m, random_state=seed, num_tries=tries, warm_start=warm)
            model.fit(X, D, y, seeded=True, standardize=True)
            candidates["CLR", (tries, warm), m] = labels(model, X, T, D, y)
    return candidates


def baseline_specs(p):
    return [("MST", p["min_leaf_size"], "mst-dams"),
            ("K-Means", None, "kmeans_dams"), ("GMM", None, "gmm_dams"),
            ("CLR", (p["clr_num_tries"], p["clr_warm_start"]), "clr_dams")]


def compare(a, b, where):
    if not np.isclose(a, b, atol=1e-12, rtol=0):
        raise ValueError(f"{where} replay failed: {a} versus {b}")


def run_seed(job):
    ds, seed, runs = job
    with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null):
        raw = cohort(ds, seed, runs[0][0]["sample_frac"])
        return calculate(ds, seed, runs, raw)


def calculate(ds, seed, runs, raw, *, fixed_only=False):
    records = []
    candidates = None
    for p, saved in runs:
        mu = p["mu_model_type"]
        assert len(raw[1]) == p["cohort_size"]
        track(seed, "μ")
        X,T,D,E,y,z,models,G = du.prepare_pilot_impl(
            *raw, p["pilot_frac"], mu, mu_hparams=p["ope_mu_hparams"], target="conversion")
        matrix = _build_mu_matrix(models, T, G.shape[1])
        def score(actions):
            return evaluate_policy_dr(T,E,z,actions,models,np.arange(G.shape[1]),None,
                                      mu_matrix=matrix)["value_mean"]
        for a,name in enumerate(UNIFORM[ds]):
            compare(score(np.full(len(T), a)), saved[name]["dr"], (ds,seed,mu,name))
        track(seed, "μ", finished=True)
        track(seed, "DAS")
        H = seg.dast_candidate_thresholds(X)
        root = {}
        variants = {} if fixed_only else p["dast_action_methods"]
        for variant, method in variants.items():
            _, _, action = seg.fit_dast_pilot_tree_at_M(
                X,D,y,G,1,H,p["min_leaf_size"],p["value_type"],method,
                logistic_action_c=p["logistic_action_c"], standardize_logistic=True,
                standardize_variance=True)
            a = int(action[0])
            root[variant] = saved[UNIFORM[ds][a]]["dr"]
            selected = saved[variant]
            if selected["best_M"] == 1:
                compare(selected["dr"],root[variant],(ds,seed,mu,variant))
            records.append((ds,mu,seed,variant,selected["best_M"],selected["n_leaves"],
                            selected["dr"],root[variant],a))
        tree = seg.DASTree(X,y,D,G,H,p["min_leaf_size"],p["value_type"],DIM,
                           standardize_variance=True,standardize_logistic=True)
        for m in tree.iter_leaf_counts(MS):
            actions,n = labels(tree,X,T,D,y)
            v = score(actions)
            key = "dast-dim-action"
            if fixed_only and m == 1:
                root[key] = v
            if key in saved and saved[key]["best_M"] == m:
                compare(v,saved[key]["dr"],(ds,seed,mu,key,m))
            track(seed, "DAS", finished=True)
            records.append((ds,mu,seed,"DAS",m,n,v,root[key],None))
        if candidates is None:
            candidates = baseline_curves(X, T, D, y, seed, [config for config, _ in runs])
        for name, config, baseline in baseline_specs(p):
            for m in MS:
                track(seed, name)
                if m == 1:
                    # All methods share the same single-segment DiM policy.
                    v, n = root[key], 1
                else:
                    actions, n = candidates[name, config, m]
                    v = score(actions)
                replay = name != "CLR" or (not fixed_only and m > 1)
                if replay and baseline in saved and saved[baseline]["best_M"] == m:
                    compare(v, saved[baseline]["dr"], (ds, seed, mu, name, m))
                track(seed, name, finished=True)
                records.append((ds, mu, seed, name, m, n, v, root[key], None))
    track(seed, None)
    return records


COLS = ["dataset","mu","seed","policy","M","segments","aipw","root_aipw","root_action"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [job for ds in UNIFORM for job in inputs(ds)]
    # Load the original local CSV once before fork.
    du.read_criteo_data("conversion",source="local")
    from analysis.plot_fixed_m_diagnostics import report
    with ProcessPoolExecutor(args.jobs) as pool:
        frames = []
        for i, rows in enumerate(pool.map(run_seed, jobs)):
            frames.append(pd.DataFrame(rows, columns=COLS))
            print(i + 1, len(jobs), rows[0][:3], flush=True)
    report(pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    main()
