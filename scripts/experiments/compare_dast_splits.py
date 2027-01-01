"""Report paired AIPW estimates for DAST split comparisons."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from das_variants import DAS_ACTIONS
from run_sims import _pkl_load


def read_scores(path, split_rule="original"):
    data = _pkl_load(path)
    params = data["params"]
    rule = params.get("split_tie_break", "original")
    if rule == "covariate_variance":
        rule = "original"
    if (params.get("only_non_negative_split")
            or params.get("leaf_tie_break", "first") != "first"
            or rule != split_rule):
        raise ValueError(f"Unexpected split rule in {path}")
    rows = {r["seed"]: r for r in data["results"]}
    if len(rows) != len(data["results"]):
        raise ValueError(f"Duplicate seeds in {path}")
    # A slow comparator can block publication even after all DAS groups finish.
    cache = path.parent / f".{path.stem}.{params.get('group_cache_id')}.groups"
    if cache.is_dir():
        for i, group in enumerate(params["algorithm_groups"]):
            if not DAS_ACTIONS.keys() & set(group):
                continue
            for seed in params["seed_plan"]:
                if seed in params["seeds"]:
                    continue
                try:
                    part, _ = _pkl_load(cache / f"{seed}.{i}.part")
                except FileNotFoundError:
                    continue
                if part["seed"] != seed or set(part) != {"seed", *group}:
                    raise ValueError(f"Unexpected group for seed {seed} in {cache}")
                rows.setdefault(seed, {}).update(part)
    return rows, params


def report(baseline, comparison):
    if not comparison.exists():
        print(f"{comparison.name}: no comparison checkpoint yet")
        return
    old, original = read_scores(baseline)
    split_rule = _pkl_load(comparison)["params"].get("split_tie_break")
    if split_rule not in {"wss", "mixed"}:
        raise ValueError(f"Expected a historical WSS or Mixed checkpoint: {comparison}")
    new, params = read_scores(comparison, split_rule)
    if (Path(params["reuse_seeds_from"]).resolve() != baseline.resolve()
            or original["data_split"] != params["data_split"]):
        raise ValueError(f"Wrong baseline for {comparison}")
    for key in ("mu_preprocessing", "dams_mu_protocol", "dams_inner_crossfit_folds", "lightgbm_clf_scale_pos_weight"):
        if params.get(key) != original.get(key):
            raise ValueError(f"{comparison}: baseline and comparison differ in {key}")
    print(f"\n{comparison.stem}   N={params['cohort_size']:,}    AIPW (new - original)")
    for name in DAS_ACTIONS:
        pairs = [(old[s][name], new[s][name]) for s in old.keys() & new.keys()
                 if name in old[s] and name in new[s]
                 and np.isfinite(old[s][name]["dr"]) and np.isfinite(new[s][name]["dr"])]
        label = f"{name:22} paired {len(pairs)}/{params['N_sim']}"
        if not pairs:
            print(label)
            continue
        scores = np.array([[a["dr"], b["dr"]] for a, b in pairs])
        leaves = np.mean([[a["n_leaves"], b["n_leaves"]] for a, b in pairs], axis=0)
        diff = (scores[:, 1] - scores[:, 0]).mean()
        print(f"{label}  {scores[:, 0].mean():.5%} -> {scores[:, 1].mean():.5%}"
              f"  {diff * 100:+.5f} pp  mean leaves {leaves[0]:.2f} -> {leaves[1]:.2f}")
        stats = [b["split_tie_stats"]["final"]["across_leaves"] for _, b in pairs]
        steps = sum(x["multi_candidate_steps"] for x in stats)
        exact = sum(x["exact"]["tie_count"] for x in stats)
        near = sum(x["within_1e_9"]["tie_count"] for x in stats)
        stat_key = "first_mixed_disagreements" if split_rule == "mixed" else "first_wss_disagreements"
        changes = sum(x[stat_key] for x in stats)
        print(f"  Final trees: {steps} steps with multiple splittable leaves, "
              f"{exact} exact ties, {near} ties within 1e-9, {changes} choices differing from the first exact maximum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    for checkpoint in args.checkpoints:
        report(args.baseline / checkpoint, args.comparison / checkpoint)
